"""POSIX session store. All monetary values are integer nanodollars.

The caller supplies a stable operation ID across retries. A newline commits an
event for replay. A successful return also guarantees fsync of log and snapshot.
Only append under session.lock. The checkpoint is disposable.
"""
import fcntl
import hashlib
import json
import os
import warnings
from contextlib import contextmanager
from pathlib import Path


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _pack(data):
    return json.dumps(dict(data, checksum=_digest(data))).encode()


def _unpack(raw):
    data = json.loads(raw)
    if not isinstance(data, dict) or data.pop("checksum", None) != _digest(data):
        raise ValueError("bad checksum")
    return data


def _empty(session):
    return dict(session_id=session, sequence=0, offset=0, confirmed=0,
                reserved={}, unsettled={}, settled={}, tripped=False,
                trips=0, resets=0, blocks=0, cursors={}, seen={})


def _apply(state, event):
    kind = event["kind"]
    key = event["request_id"]
    amount = event["amount"]
    if kind == "request_admitted":
        state["reserved"][key] = amount
    elif kind == "request_interrupted":
        state["unsettled"][key] = max(state["reserved"].pop(key, 0), amount)
    elif kind == "request_completed":
        state["reserved"].pop(key, None)
        state["unsettled"].pop(key, None)
        state["confirmed"] += amount
        state["settled"][key] = amount
    elif kind == "usage_observed":
        state["confirmed"] += amount
    elif kind == "fuse_tripped":
        state["tripped"] = True
        state["trips"] += 1
    elif kind == "fuse_reset":
        state["tripped"] = False
        state["resets"] += 1
    elif kind == "request_blocked":
        state["blocks"] += 1
    elif kind not in ("tool_started", "tool_finished", "cursor", "state", "owner"):
        raise ValueError("unknown event")
    if event["source"]:
        state["cursors"][event["source"]] = event["cursor"]
    if "projection" in event:
        state["projection"] = event["projection"]
        tripped = event["projection"]["fuse"]["tripped"]
        if tripped and not state["tripped"]:
            state["trips"] += 1
        state["tripped"] = tripped
    if event.get("logical"):
        logical = state.setdefault("logical", {})
        key, blocks = event["logical"], event["blocks"]
        if "charged" in blocks:
            # M2 recorded the first paid usage only on the observation.
            usage = logical.get(key, {}).get("usage") or event.get("observation", {}).get("usage")
            if usage and any(usage.values()):
                blocks = dict(tools=blocks["tools"], usage=usage)
        logical[key] = blocks
        state["logical_version"] = 2
    state["sequence"] = event["sequence"]
    state["seen"][event["event_id"]] = event["sequence"]


class SessionStore:
    def __init__(self, home, session_id, *, fault=lambda point: None):
        self.session = session_id
        internal = hashlib.sha256(session_id.encode()).hexdigest()
        self.path = Path(home) / "sessions" / internal
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.snapshot = self.path / "state.json"
        self.fault = fault

    def view(self):
        """Capture a consistent journal prefix without holding the lock during rendering."""
        with self._locked() as (_, state):
            end = state["offset"]
        observations = []
        with (self.path / "events.jsonl").open("rb") as log:
            while log.tell() < end:
                line = log.readline()
                if not line:
                    raise ValueError("journal truncated while reading")
                try:
                    entry = _unpack(line)
                except ValueError:
                    continue  # recovery already warned
                if "observation" in entry:
                    if entry.get("logical"):
                        entry["observation"]["logical_id"] = entry["logical"]
                    observations.append(entry["observation"])
        return state, observations

    @contextmanager
    def _locked(self):
        with (self.path / "session.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with (self.path / "events.jsonl").open("a+b", buffering=0) as log:
                yield log, self._recover(log)

    def _recover(self, log):
        stat = os.fstat(log.fileno())
        minimum_sequence = 0
        try:
            state = _unpack(self.snapshot.read_bytes())
            minimum_sequence = state["sequence"]
            if (state["session_id"] != self.session or state["offset"] > stat.st_size
                    or (state["offset"] == stat.st_size and state["mtime"] != stat.st_mtime_ns)):
                raise ValueError("checkpoint mismatch")
            if state.get("logical") and not state.get("logical_version"):
                state = _empty(self.session)  # one-time replay of M2 block baselines
            elif state["offset"] == stat.st_size:
                return state
        except FileNotFoundError:
            state = _empty(self.session)
        except (ValueError, KeyError, TypeError) as exc:
            warnings.warn(f"rebuilding state.json: {exc}")
            state = _empty(self.session)

        # Use a separate buffered reader for full rebuilds. The writer stays
        # unbuffered so the fault hooks correspond to actual writes.
        with (self.path / "events.jsonl").open("rb") as reader:
            fragment = self._replay(reader, state)
        if state["sequence"] < minimum_sequence:
            raise ValueError("journal lost previously checkpointed events")
        if fragment:
            # Only seal uncommitted bytes after validating the journal prefix.
            self._write(log, b"!\n")
        os.fsync(log.fileno())
        self._checkpoint(log, state)
        return state

    def _replay(self, reader, state):
        reader.seek(state["offset"])
        for line in reader:
            if not line.endswith(b"\n"):
                warnings.warn(f"truncated event at {state['offset']}")
                return True
            try:
                event = _unpack(line)
            except ValueError as exc:
                warnings.warn(f"corrupt event at {state['offset']}: {exc}")
            else:
                if (event["session_id"] != self.session or event["schema_version"] != 1
                        or event["sequence"] != state["sequence"] + 1
                        or event["event_id"] in state["seen"]):
                    raise ValueError("invalid session, schema or sequence")
                _apply(state, event)
            state["offset"] = reader.tell()
        return False

    @staticmethod
    def _write(file, raw):
        while raw:
            written = file.write(raw)
            if not written:
                raise OSError("short write")
            raw = raw[written:]

    def _checkpoint(self, log, state):
        stat = os.fstat(log.fileno())
        state.update(offset=stat.st_size, mtime=stat.st_mtime_ns)
        tmp = self.path / "state.tmp"
        with tmp.open("wb", buffering=0) as file:
            data = _pack(state)
            mid = len(data) // 2
            self._write(file, data[:mid])
            self.fault("mid_snapshot")
            self._write(file, data[mid:])
            os.fsync(file.fileno())
        self.fault("before_replace")
        os.replace(tmp, self.snapshot)
        self.fault("after_replace")
        directory = os.open(self.path, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def read(self):
        with self._locked() as (_, state):
            return state

    def _commit(self, log, state, kind, event_id, amount, request_id="", source="", cursor=0, **details):
        if type(amount) is not int or amount < 0 or not isinstance(event_id, str) or not event_id:
            raise ValueError("expected stable event ID and nonnegative integer amount")
        if event_id in state["seen"]:
            return
        if kind in ("request_admitted", "request_completed", "request_interrupted"):
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("missing request ID")
            if request_id in state["settled"]:
                return
            if kind != "request_completed" and request_id in state["unsettled"]:
                return
            if kind == "request_admitted" and request_id in state["reserved"]:
                return
        status = {"request_admitted": "ESTIMATED", "request_completed": "COMPLETE",
                  "request_interrupted": "MISSING", "usage_observed": "COMPLETE"}
        event = dict(schema_version=1, session_id=self.session, sequence=state["sequence"] + 1,
                     kind=kind, event_id=event_id, request_id=request_id, amount=amount,
                     metering_status=status.get(kind, "NOT_APPLICABLE"), source=source, cursor=cursor)
        event.update(details)
        _apply(state, event)
        data = _pack(event)
        mid = len(data) // 2
        self.fault("before_append")
        self._write(log, data[:mid])
        self.fault("mid_append")
        self._write(log, data[mid:])
        self.fault("before_newline")
        self._write(log, b"\n")
        self.fault("after_newline")
        os.fsync(log.fileno())
        self.fault("after_fsync")
        self._checkpoint(log, state)

    def record(self, kind, event_id, amount=0, *, request_id=""):
        with self._locked() as (log, state):
            self._commit(log, state, kind, event_id, amount, request_id)
            return state

    def ingest(self, path, parse):
        """parse(dict) returns a charge. Input file generations are append-only."""
        with self._locked() as (log, state), Path(path).open("rb") as source:
            stat = os.fstat(source.fileno())
            key = f"{stat.st_dev}:{stat.st_ino}"
            source.seek(state["cursors"].get(key, 0))
            for line in source:
                if not line.endswith(b"\n"):
                    break
                end = source.tell()
                try:
                    row = json.loads(line)
                except ValueError:
                    warnings.warn(f"corrupt transcript ending at {end}")
                    break
                self._commit(log, state, "usage_observed", f"line:{key}:{end}",
                             parse(row), source=key, cursor=end)
            return state
