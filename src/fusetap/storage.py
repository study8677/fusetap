"""One SQLite WAL per session. Money is in integer nanodollars.

Events and their projection commit together. Legacy JSONL is input only.
"""
import hashlib
import json
import os
import sqlite3
import time
import warnings
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


class DatabaseBusyError(TimeoutError):
    """SQLite could not acquire the session lock within the busy timeout."""


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _pack(data):
    return json.dumps(dict(data, checksum=_digest(data)), allow_nan=False).encode()


def _unpack(raw):
    data = json.loads(raw)
    if not isinstance(data, dict) or data.pop("checksum", None) != _digest(data):
        raise ValueError("bad checksum")
    return data


def _empty(session):
    return dict(session_id=session, sequence=0, confirmed=0, index_digest="",
                reserved={}, unsettled={}, tripped=False,
                trips=0, resets=0, blocks=0, cursors={})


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
    elif kind == "usage_observed":
        state["confirmed"] += amount
    elif kind == "fuse_tripped":
        state["tripped"] = True
        state["trips"] += 1
    elif kind == "fuse_reset":
        state["tripped"] = False
        state["resets"] += 1
        state.pop("rate_history", None)
        for turn in state.get("logical", {}).values():
            turn.pop("pending_tools", None)
        for cursor in state["cursors"].values():
            if isinstance(cursor, dict):
                cursor.pop("prefix_offsets", None)
                for context in cursor.get("contexts", {}).values():
                    for name in list(context):
                        if name.startswith("_pending_"):
                            del context[name]
    elif kind == "request_blocked":
        state["blocks"] += 1
    elif kind not in ("tool_started", "tool_finished", "cursor", "state", "owner"):
        raise ValueError("unknown event")
    if event["source"]:
        state["cursors"][event["source"]] = event["cursor"]
    if event.get("tool_links"):
        state.setdefault("tool_links", {}).update(event["tool_links"])
    if event.get("turn_alias"):
        state.setdefault("turn_aliases", {})[event["turn_alias"]] = event["logical"]
    # Keep one sample per charge in the journal. Only the session checkpoint
    # needs the full history since reset, including late or future charges.
    if "rate_sample" in event:
        state.setdefault("rate_history", []).append(event["rate_sample"])
    if "projection" in event:
        projection = event["projection"]
        # Legacy snapshots appended each charge last and evicted older rows.
        # Recover each addition once, using its original integer ledger amount.
        window = projection.get("window")
        if (window and kind in ("request_completed", "usage_observed")
                and window != state.get("projection", {}).get("window")):
            row = window[-1]
            state.setdefault("rate_history", []).append([row[0], amount, row[2] if len(row) > 2 else ""])
        # Older journals may contain a stale state save after a trip. Only
        # fuse_reset (above) can clear the latch and its original diagnosis.
        if state["tripped"] and not projection["fuse"]["tripped"]:
            fuse = state.get("projection", {}).get("fuse", {})
            projection = dict(projection, fuse=dict(fuse, tripped=True))
        if projection["fuse"]["tripped"] and not state["tripped"]:
            state["trips"] += 1
            state["tripped"] = True
        state["projection"] = projection
    if event.get("logical"):
        logical = state.setdefault("logical", {})
        key, blocks = event["logical"], event["blocks"]
        paid = logical.get(key, {}).get("paid", 0) + amount
        if paid < 0:
            raise ValueError("correction exceeds logical request charge")
        if "charged" in blocks:
            # M2 recorded the first paid usage only on the observation.
            usage = logical.get(key, {}).get("usage") or event.get("observation", {}).get("usage")
            if usage and any(usage.values()):
                blocks = dict(tools=blocks["tools"], usage=usage)
        logical[key] = dict(blocks, paid=paid)
        state["logical_version"] = 2
    state["sequence"] = event["sequence"]
    settled = event["request_id"] if kind == "request_completed" else None
    state["index_digest"] = _digest((state["index_digest"], event["sequence"],
                                     event["event_id"], settled, amount))


def _busy(exc):
    return getattr(exc, "sqlite_errorcode", 0) & 255 == sqlite3.SQLITE_BUSY


def _enable_wal(db, timeout):
    # Concurrent first opens can race on the journal mode change. SQLite may
    # bypass its busy handler for this lock upgrade, so retry just this PRAGMA.
    deadline = time.monotonic() + timeout
    while True:
        try:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise RuntimeError("SQLite WAL unavailable")
            return
        except sqlite3.OperationalError as exc:
            if not _busy(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _history(db, state):
    """Materialize the legacy dictionaries only for public snapshot callers."""
    seen = dict(db.execute("SELECT event_id, sequence FROM events"))
    if len(seen) != state["sequence"]:
        raise ValueError("journal sequence gap")
    settled = dict(db.execute("SELECT settled, amount FROM events WHERE settled IS NOT NULL"))
    return dict(state, seen=seen, settled=settled)


class _Index:
    """Membership checks inside a write transaction use the unique indexes."""
    def __init__(self, db, query):
        self.db = db
        self.query = query

    def __contains__(self, key):
        return self.db.execute(self.query, (key,)).fetchone() is not None


class SessionStore:
    def __init__(self, home, session_id, *, fault=lambda point: None, timeout=10.0):
        self.session = session_id
        internal = hashlib.sha256(session_id.encode()).hexdigest()
        self.path = Path(home) / "sessions" / internal
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db_path = self.path / "state.db"
        self.snapshot = self.path / "state.json"  # legacy checkpoint, never overwritten
        self.timeout = timeout
        self.fault = fault

    @contextmanager
    def _transaction(self, write=False, *, inspect=False):
        # connect(timeout=...) installs SQLite's busy_timeout in milliseconds.
        try:
            if not self.db_path.exists():
                self._publish_initial_db(inspect)
            mode = "ro" if inspect else "rw"
            target = self.db_path.absolute().as_uri() + "?mode=" + mode
            with closing(sqlite3.connect(target, uri=True, timeout=self.timeout,
                                         isolation_level=None)) as db, db:
                if not inspect:
                    # Setting journal_mode can itself write a header to a zero-byte file.
                    if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                        raise ValueError("unsupported session database version")
                    _enable_wal(db, self.timeout)
                    db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                    raise ValueError("unsupported session database version")
                yield db
        except sqlite3.OperationalError as exc:
            if _busy(exc):
                raise DatabaseBusyError(f"session database busy: {self.db_path}") from exc
            raise

    def _publish_initial_db(self, inspect):
        # Commit a self-contained file before publication. Concurrent first
        # opens can only link one winner and never overwrite a live ledger.
        with TemporaryDirectory(dir=self.path) as tmp:
            staged = Path(tmp) / "state.db"
            with closing(sqlite3.connect(staged, isolation_level=None)) as db, db:
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE")
                self._initialize(db, inspect)
                db.commit()
                _enable_wal(db, self.timeout)
            try:
                os.link(staged, self.db_path)
            except FileExistsError:
                pass

    def _initialize(self, db, inspect):
        db.execute("""CREATE TABLE events (
            sequence INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL,
            settled TEXT UNIQUE, amount INTEGER NOT NULL, payload BLOB NOT NULL)""")
        db.execute("""CREATE TABLE session (
            id INTEGER PRIMARY KEY CHECK(id=1), session_id TEXT NOT NULL,
            sequence INTEGER NOT NULL, projection BLOB)""")
        state = _empty(self.session)
        legacy = self.path / "events.jsonl"
        if legacy.exists():
            seen = _Index(db, "SELECT 1 FROM events WHERE event_id=?")
            with legacy.open("rb") as log:
                for number, line in enumerate(log, 1):
                    if not line.endswith(b"\n"):
                        warnings.warn(f"truncated event at line {number}")
                        break
                    try:
                        event = _unpack(line)
                    except ValueError as exc:
                        warnings.warn(f"corrupt event at line {number}: {exc}")
                        continue
                    if event["event_id"] in seen:
                        continue
                    self._insert(db, state, event)
                    self.fault("during_migration")
        if self.snapshot.exists():
            try:
                checkpoint = _unpack(self.snapshot.read_bytes())
            except ValueError as exc:
                warnings.warn(f"rebuilding legacy checkpoint: {exc}")
            else:
                if checkpoint["session_id"] != self.session or checkpoint["sequence"] > state["sequence"]:
                    raise ValueError("journal lost previously checkpointed events")
        if not state["sequence"] and legacy.exists() and (inspect or legacy.stat().st_size):
            raise ValueError("journal lost all valid events")
        db.execute("INSERT INTO session VALUES (1, ?, ?, ?)",
                   (self.session, state["sequence"], _pack(state)))
        db.execute("PRAGMA user_version=1")

    def _insert(self, db, state, event):
        if (event.get("schema_version") != 1 or event["session_id"] != self.session
                or event["sequence"] != state["sequence"] + 1):
            raise ValueError("invalid session, schema or sequence")
        key = event["request_id"] if event["kind"] == "request_completed" else None
        db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                   (event["sequence"], event["event_id"], key, event["amount"], _pack(event)))
        self.fault("after_insert")
        _apply(state, event)

    def _events(self, db):
        rows = db.execute("SELECT sequence, event_id, settled, amount, payload FROM events ORDER BY sequence")
        for expected, (seq, event_id, settled, amount, raw) in enumerate(rows, 1):
            if seq != expected:
                raise ValueError("journal sequence gap")
            event = _unpack(raw)
            key = event["request_id"] if event["kind"] == "request_completed" else None
            if (event.get("schema_version") != 1 or event["session_id"] != self.session or event["sequence"] != seq
                    or event["event_id"] != event_id or key != settled or event["amount"] != amount):
                raise ValueError("event index mismatch")
            yield event

    def _state(self, db):
        row = db.execute("SELECT session_id, sequence, projection FROM session").fetchone()
        if not row or row[0] != self.session:
            raise ValueError("missing or mismatched session")
        count, first, last = db.execute(
            "SELECT count(*), coalesce(min(sequence), 0), coalesce(max(sequence), 0) FROM events"
        ).fetchone()
        if count != row[1] or last != row[1] or (count and first != 1):
            raise ValueError("journal lost previously committed events")
        if row[2] is not None:
            try:
                state = _unpack(row[2])
                # Projections predating the index digest need verified replay.
                if (state["sequence"] == row[1] and state["session_id"] == self.session
                        and "index_digest" in state):
                    return state
            except ValueError as exc:
                warnings.warn(f"rebuilding projection: {exc}")
        state = _empty(self.session)
        for event in self._events(db):
            _apply(state, event)
        return state

    @contextmanager
    def _locked(self):
        with self._transaction(write=True) as db:
            self.fault("after_begin")
            state = self._state(db)
            sequence = state["sequence"]
            # Check the lookup columns against evidence derived from committed
            # events, without decoding every observation on each admission.
            digest = ""
            for row in db.execute("SELECT sequence, event_id, settled, amount FROM events ORDER BY sequence"):
                digest = _digest((digest, *row))
            if digest != state["index_digest"]:
                raise ValueError("event index mismatch")
            state["seen"] = _Index(db, "SELECT 1 FROM events WHERE event_id=?")
            state["settled"] = _Index(db, "SELECT 1 FROM events WHERE settled=?")
            yield db, state
            if state["sequence"] == sequence:
                return
            self.fault("before_projection")
            snapshot = {k: v for k, v in state.items() if k not in ("seen", "settled")}
            db.execute("UPDATE session SET sequence=?, projection=?", (state["sequence"], _pack(snapshot)))
            self.fault("before_commit")
            db.commit()
            self.fault("after_commit")
        self.fault("after_close")

    def read(self):
        with self._transaction() as db:
            return _history(db, self._state(db))

    def view(self, *, diagnostics=False):
        """Read state, observations and optional DB checks from one snapshot."""
        with self._transaction(inspect=diagnostics) as db:
            state = _history(db, self._state(db))
            if diagnostics:
                health = db.execute("PRAGMA quick_check(1)").fetchone()[0]
                if health != "ok":
                    raise ValueError(f"SQLite quick_check failed: {health}")
                state["storage"] = dict(backend="sqlite", health=health, event_count=state["sequence"],
                                        journal_mode=db.execute("PRAGMA journal_mode").fetchone()[0])
            observations = []
            for entry in self._events(db):
                if "observation" in entry:
                    if entry.get("logical"):
                        entry["observation"]["logical_id"] = entry["logical"]
                    observations.append(entry["observation"])
            return state, observations

    def iter_events(self):
        """Return ordered event dictionaries, independent of the DB connection."""
        with self._transaction() as db:
            self._state(db)
            return iter(list(self._events(db)))

    def write_jsonl(self, out, *, require_events=False):
        """Write a consistent snapshot to a binary stream, verifying each row."""
        with self._transaction(inspect=True) as db:
            state = self._state(db)
            if require_events and not state["sequence"]:
                raise ValueError("Empty session: no events to export")
            for event in self._events(db):
                remaining = memoryview(_pack(event) + b"\n")
                while remaining:
                    written = out.write(remaining)
                    if type(written) is not int or not 0 < written <= len(remaining):
                        raise OSError("invalid JSONL write count")
                    remaining = remaining[written:]

    def export_jsonl(self, dest, *, overwrite=True, require_events=False):
        """Atomically publish a checksummed, replayable JSONL snapshot."""
        dest = Path(dest)
        name = dest.name.lower()
        parent = dest.parent.resolve()
        in_session = parent.parent == self.path.parent.resolve() or parent == self.path.resolve()
        if (name in {"state.db", "state.db-shm", "state.db-wal", "state.db-journal"}
                or (in_session and name in {"owner.lock", "runtime.json", "runtime.tmp"})
                or (in_session and name in {"state.json", "events.jsonl"} and dest.exists())):
            raise ValueError("cannot overwrite session data")
        out = NamedTemporaryFile(dir=dest.parent, delete=False)
        try:
            with out:
                self.write_jsonl(out, require_events=require_events)
                out.flush()
                os.fsync(out.fileno())
            if overwrite:
                os.replace(out.name, dest)
            else:
                # Atomically publish without clobbering an existing destination.
                os.link(out.name, dest)
        finally:
            Path(out.name).unlink(missing_ok=True)
        return dest

    def _commit(self, db, state, kind, event_id, amount, request_id="", source="", cursor=0, **details):
        if type(amount) is not int or not isinstance(event_id, str) or not event_id:
            raise ValueError("expected stable event ID and nonnegative integer amount")
        if amount < 0:
            # Only a reconciled transcript snapshot may credit part of the
            # same request, e.g. a hook reported a prompt before its cache split.
            old = state.get("logical", {}).get(details.get("logical"), {})
            if kind != "usage_observed" or not details.get("blocks") or -amount > old.get("paid", 0):
                raise ValueError("expected nonnegative integer amount")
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
        self.fault("before_insert")
        self._insert(db, state, event)
        self.fault("after_apply")

    def record(self, kind, event_id, amount=0, *, request_id=""):
        with self._locked() as (db, state):
            self._commit(db, state, kind, event_id, amount, request_id)
            return _history(db, state)

    def ingest(self, path, parse):
        """parse(dict) returns a charge. Input file generations are append-only."""
        with self._locked() as (db, state), Path(path).open("rb") as source:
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
                self._commit(db, state, "usage_observed", f"line:{key}:{end}",
                             parse(row), source=key, cursor=end)
            return _history(db, state)
