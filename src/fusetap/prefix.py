"""Bounded, process-local prefix comparisons for proxy and transcript requests."""
from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass
from itertools import islice, zip_longest

from .detector import missed_cache_tokens, stable_json
from .models import FuseConfig, WASTED_USD_BASIS
from .pricing import get_default_engine, normalize_model_name

MAX_BASELINES = 32
MAX_MESSAGES = 1024
MAX_BLOCKS = 64
MAX_CHARS = 4096
MAX_TOOLS = 128
MAX_NAMES = 8
_ROLES = ("system", "developer", "user", "assistant", "model", "tool", "function")
# Change tags in diagnostics cannot be matched against a dictionary of known
# prompts offline. Never serialize the key, the baseline, or the chunk hashes.
_KEY = os.urandom(32)


def _digest(text):
    return hashlib.blake2b(text.encode("utf8", "replace"), key=_KEY, digest_size=8).hexdigest()


def _items(value):
    return value if isinstance(value, list) else [] if value is None else [value]


def _hour_cache(value):
    if isinstance(value, list):
        return any(_hour_cache(item) for item in value)
    if isinstance(value, dict):
        control = value.get("cache_control")
        return (isinstance(control, dict) and control.get("ttl") == "1h"
                or _hour_cache(value.get("content")))
    return False


def _role(msg):
    role = msg.get("role") if isinstance(msg, dict) else "user"
    return role if role in _ROLES else "other"


def _system_blocks(body, messages):
    for field in ("system", "instructions", "systemInstruction", "system_instruction"):
        value = body.get(field)
        if isinstance(value, dict) and "parts" in value:
            value = value["parts"]
        for block in _items(value):
            yield field, block, -1
    for index, msg in enumerate(messages):
        if _role(msg) in ("system", "developer"):
            for block in _items(msg.get("content")):
                yield msg["role"], block, index


def _block(source, block, remaining):
    text = block.get("text") if isinstance(block, dict) else block
    if not isinstance(text, str):
        text = ""
    # Hash successive prefixes, not individual characters. Equal characters
    # in different positions do not expose a substitution pattern.
    rolling = hashlib.blake2b(key=_KEY, digest_size=8)
    positions = []
    for char in text[:remaining]:
        rolling.update(char.encode("utf8", "replace"))
        positions.append(rolling.digest())
    return _digest(stable_json([source, block])), len(text), positions


def _tools(raw):
    occurrences = {}
    for tool in _items(raw):
        if not isinstance(tool, dict):
            continue
        declarations = tool.get("functionDeclarations", tool.get("function_declarations"))
        for fn in _items(declarations if declarations is not None else tool):
            if not isinstance(fn, dict):
                continue
            spec = fn.get("function", fn)
            name = spec.get("name") if isinstance(spec, dict) else None
            if not name:
                name = fn.get("type") or (next(iter(fn)) if len(fn) == 1 else "tool")
            if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII):
                name = "tool#" + _digest(stable_json(name))[:8]
            count = occurrences[name] = occurrences.get(name, 0) + 1
            yield name if count == 1 else f"{name}#{count}", _digest(stable_json(fn))


@dataclass
class _Snapshot:
    blocks: list
    tools_hash: str
    tools: dict | None
    messages: list
    reads: int
    timestamp: float
    ttl: int

    @classmethod
    def capture(cls, body, reads, timestamp):
        messages = _items(next((body[k] for k in ("messages", "contents", "input", "prompt")
                                if k in body), None))
        tools = body.get("tools") or []
        blocks = []
        remaining = MAX_CHARS
        for source, block, index in islice(_system_blocks(body, messages), MAX_BLOCKS):
            signature = _block(source, block, remaining)
            remaining -= len(signature[2])
            blocks.append((*signature, index))
        history = []
        for index, msg in enumerate(messages[:MAX_MESSAGES]):
            history.append((index, _role(msg), _digest(stable_json(msg))))
        ttl = 3600 if _hour_cache([body, body.get("system"), messages, tools]) else 300
        entries = list(islice(_tools(tools), MAX_TOOLS + 1))
        return cls(blocks, _digest(stable_json(tools)), None if len(entries) > MAX_TOOLS else dict(entries),
                   history, reads, timestamp, ttl)


def _changes(old, new):
    changes = {}
    empty = ("-", 0, ())
    for i, (a, b) in enumerate(zip_longest(old.blocks, new.blocks, fillvalue=empty)):
        if a is empty and b[3] >= len(old.messages):
            break  # A system/developer message appended after the old prefix.
        if a[:3] == b[:3]:
            continue
        info = dict(block_index=i, old_hash=a[0], new_hash=b[0], old_chars=a[1], new_chars=b[1])
        for j, (left, right) in enumerate(zip_longest(a[2], b[2])):
            if left != right:
                info["offset"] = j
                break
        changes["system_prompt"] = info
        break
    if old.tools_hash != new.tools_hash:
        before, after = old.tools, new.tools
        info = {}
        if before is None or after is None:
            info["truncated"] = True
        else:
            for key, names in (
                ("added", after.keys() - before.keys()),
                ("removed", before.keys() - after.keys()),
                ("changed", {n for n in before.keys() & after.keys() if before[n] != after[n]}),
            ):
                info[key] = sorted(names)[:MAX_NAMES]
                if len(names) > MAX_NAMES:
                    info["truncated"] = True
            if before == after:
                info["order_changed"] = list(before) != list(after)
        changes["tools"] = info
    for a, b in zip_longest(old.messages, new.messages):
        if a is None:  # An append preserves the entire observed history.
            break
        if a != b:
            changes["messages"] = dict(index=a[0], old_role=a[1], new_role=b[1] if b else "-",
                                       old_hash=a[2], new_hash=b[2] if b else "-")
            break
    return changes


class PrefixMonitor:
    """Compare completed turns, retaining only a bounded set of fingerprints."""

    def __init__(self, engine=None, min_tokens=FuseConfig.cache_avalanche_min_tokens):
        self.history = {}
        self.engine = engine
        self.min_tokens = max(1, int(min_tokens))

    @staticmethod
    def _key(event):
        return event.session_id, event.provider, normalize_model_name(event.model), event.agent_key

    def forget(self, event):
        self.history.pop(self._key(event), None)

    def eligible(self, event):
        return (event.metering_status == "COMPLETE" and event.status_code < 400
                and not event.blocked and event.usage.total_prompt_tokens >= self.min_tokens)

    def observe(self, event, body, *, warm_sibling=False):
        event.prefix_diff = {}
        if not self.eligible(event):
            return ""
        key = self._key(event)
        now = event.timestamp or time.time()
        read = event.usage.cache_read_tokens
        new = _Snapshot.capture(body, read, now)
        old = self.history.pop(key, None)
        self.history[key] = new
        if len(self.history) > MAX_BASELINES:
            del self.history[next(iter(self.history))]

        cause = ""
        changes = {}
        elapsed = max(0, int(now - old.timestamp)) if old else 0
        if old and old.reads - read >= max(2, old.reads * 0.5):
            changes = _changes(old, new)
            if changes:
                cause = {"system_prompt": "system_prompt_mutated", "tools": "tools_mutated",
                         "messages": "prefix_mutated"}[next(iter(changes))]
            elif elapsed >= old.ttl:
                cause = "ttl_expired"
        elif not old and not read and (warm_sibling or any(
                k[:3] == key[:3] and v.reads for k, v in self.history.items())):
            cause = "new_subagent_cold_start"
        if cause:
            missed = missed_cache_tokens(old.reads, event.usage) if old else 0
            engine = self.engine or get_default_engine()
            waste = engine.cache_miss_cost(event.model, missed, prompt_tokens=event.usage.total_prompt_tokens)
            event.prefix_diff = dict(cause=cause, tag=f"[CAUSE: {cause}]", elapsed_sec=elapsed,
                                     confidence="medium" if changes else "low",
                                     wasted_tokens=missed, wasted_usd=waste,
                                     wasted_usd_basis=WASTED_USD_BASIS,
                                     price_fallback=engine.resolve(event.model)[2], **changes)
        return cause
