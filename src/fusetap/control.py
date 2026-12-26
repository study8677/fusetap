"""Single local proxy owner and CLI reset dispatch."""
import fcntl
import http.client
import ipaddress
import json
import os
import secrets
from contextlib import closing, contextmanager

from .ledger import events_path, reset_fuse_state
from .models import FuseState


def is_loopback(host):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback


@contextmanager
def ownership(directory):
    path = directory / "owner.lock"
    while True:
        with path.open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            # A previous owner may have unlinked this inode between open and
            # flock. Never claim ownership on a detached lock.
            try:
                if not os.path.samestat(path.stat(), os.fstat(lock.fileno())):
                    continue
            except FileNotFoundError:
                continue
            try:
                yield True
            finally:
                path.unlink(missing_ok=True)
            return


@contextmanager
def active_owner(breaker, port, host="127.0.0.1"):
    directory = events_path(breaker.session_id, breaker.base_dir).parent
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    with ownership(directory) as acquired:
        if not acquired:
            raise RuntimeError("Session already has an active proxy")
        path = directory / "runtime.json"
        temp = path.with_suffix(".tmp")
        try:
            path.unlink(missing_ok=True)
            temp.unlink(missing_ok=True)
            breaker.recover_owner()
            token = secrets.token_urlsafe(32)
            with os.fdopen(os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as fh:
                json.dump(dict(host=host, port=port, token=token, pid=os.getpid()), fh)
            temp.replace(path)
            yield token
        finally:
            temp.unlink(missing_ok=True)
            path.unlink(missing_ok=True)


def reset_session(session_id, home):
    directory = events_path(session_id, home).parent
    path = directory / "runtime.json"
    with ownership(directory) as offline:
        if offline:
            path.unlink(missing_ok=True)
            path.with_suffix(".tmp").unlink(missing_ok=True)
            return reset_fuse_state(session_id, home)
        try:
            runtime = json.loads(path.read_text())
            if not isinstance(runtime, dict):
                raise ValueError("invalid control metadata")
            host = runtime.get("host", "127.0.0.1")
            port = runtime["port"]
            if (not isinstance(host, str) or not is_loopback(host)
                    or type(port) is not int or not 0 < port <= 65535):
                raise ValueError("invalid loopback control address")
            with closing(http.client.HTTPConnection(host, port, timeout=5)) as conn:
                conn.request("POST", "/_fusetap/reset", headers={
                    "Authorization": "Bearer " + runtime["token"]})
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError("Active reset rejected")
                state = FuseState.from_dict(json.loads(response.read())["state"])
                if state.session_id != session_id or state.tripped:
                    raise RuntimeError("Active reset returned unexpected session state")
                return state
        except FileNotFoundError as exc:
            raise RuntimeError("Session control is starting or stopping. Retry reset.") from exc
        except (http.client.HTTPException, OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Active proxy control request failed: {exc}") from exc
