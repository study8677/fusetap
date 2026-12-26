"""Single local proxy owner and CLI reset dispatch."""
import fcntl
import http.client
import json
import os
import secrets
from contextlib import contextmanager

from .ledger import events_path, reset_fuse_state
from .models import FuseState


@contextmanager
def ownership(directory):
    with (directory / "owner.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


@contextmanager
def active_owner(breaker, port):
    directory = events_path(breaker.session_id, breaker.base_dir).parent
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    with ownership(directory) as acquired:
        if not acquired:
            raise RuntimeError("Session already has an active proxy")
        breaker.recover_owner()
        token = secrets.token_urlsafe(32)
        path = directory / "runtime.json"
        temp = path.with_suffix(".tmp")
        temp.unlink(missing_ok=True)
        with os.fdopen(os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as fh:
            json.dump(dict(port=port, token=token, pid=os.getpid()), fh)
        temp.replace(path)
        try:
            yield token
        finally:
            path.unlink(missing_ok=True)


def reset_session(session_id, home):
    directory = events_path(session_id, home).parent
    with ownership(directory) as offline:
        if offline:
            return reset_fuse_state(session_id, home)
        runtime = json.loads((directory / "runtime.json").read_text())
        conn = http.client.HTTPConnection("127.0.0.1", runtime["port"], timeout=5)
        try:
            conn.request("POST", "/_fusetap/reset", headers={
                "Authorization": "Bearer " + runtime["token"]})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError("Active reset rejected")
            return FuseState.from_dict(json.loads(response.read())["state"])
        except http.client.HTTPException as exc:
            raise RuntimeError(f"Active proxy control request failed: {exc}") from exc
        finally:
            conn.close()
