"""Regression checks for the Wave 1 proxy, pricing and receipt audit."""
import asyncio
import gzip
import io
import json
import math
import zlib
from contextlib import nullcontext
from itertools import permutations
from unittest.mock import patch

import pytest

from fusetap import (
    CircuitBreaker, FuseConfig, FuseState, PricingEngine, Provider, RequestEvent,
    SessionSummary, UsageRecord, calculate_cost, extract_usage_from_google, extract_usage_from_openai,
    load_events, summarize_events, summarize_session,
)
from fusetap.control import reset_session
from fusetap.ledger import NANO
from fusetap.prefix import PrefixMonitor
from fusetap.proxy import FuseTapProxyServer, ProxyConfig, _decode, _meter
from fusetap.receipt import render_receipt, render_status

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
GEMINI = "/v1beta/models/gemini-2.5-flash:generateContent"
DONE = b"data: [DONE]\n\n"
SSE = {"content-type": "text/event-stream"}
ENGINE = PricingEngine(load_env=False)


def frame(**obj):
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def meter(wire, path=CHAT, provider=Provider.OPENAI, sse=True, encoding=""):
    event = RequestEvent(provider=provider, endpoint=path, metering_status="MISSING")
    _meter(event, wire, encoding, sse, True, ENGINE)
    return event


def server(**options):
    br = CircuitBreaker("audit", FuseConfig(**options), engine=ENGINE)
    br.recover_owner()
    return FuseTapProxyServer(ProxyConfig(), br, io.StringIO())


async def request(proxy, path=RESPONSES, body=None):
    """Drive the real handler, including h11 framing, admission and settlement."""
    import h11
    import httpx

    proxy.h11, proxy.httpx, proxy._control_only_address = h11, httpx, None
    data = json.dumps(body if body is not None else {"model": "gpt-5", "input": "hi"}).encode()
    reader = asyncio.StreamReader()
    reader.feed_data(f"POST {path} HTTP/1.1\r\nHost: local\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    writer = io.BytesIO()
    writer.drain = lambda: asyncio.sleep(0)
    await proxy._handle(reader, writer, h11.Connection(h11.SERVER))
    return writer.getvalue()


def post(proxy, wire=b'{"usage":{"output_tokens":1}}', *, headers=(), **kwargs):
    import httpx

    async def run():
        def upstream(req):
            return httpx.Response(200, headers=headers, stream=httpx.ByteStream(wire))

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy.client:
            return await request(proxy, **kwargs)

    return asyncio.run(run())


@pytest.mark.parametrize("threshold,prior", [(2, 0), (3, 0), (4, 1), (5, 2)])
def test_preflight_counts_pending_once(threshold, prior, drop_projection):
    import httpx

    proxy = server(max_loop=threshold, max_cost=0)
    for _ in range(prior):
        assert post(proxy).split()[1] == b"200"

    async def burst():
        gate = asyncio.Event()
        sent = []

        async def upstream(req):
            sent.append(req)
            await gate.wait()
            return httpx.Response(200, stream=httpx.ByteStream(b'{"usage":{"output_tokens":1}}'))

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy.client:
            jobs = [asyncio.create_task(request(proxy)) for _ in range(threshold + 1)]
            await asyncio.sleep(0)  # Every handler has either blocked or reached the gate.
            before_feedback = len(sent)
            gate.set()
            replies = await asyncio.gather(*jobs)
        assert before_feedback == threshold - prior - 1
        assert [r.split()[1] for r in replies].count(b"429") == prior + 2

    asyncio.run(burst())
    drop_projection("audit")
    restored = CircuitBreaker.from_ledger("audit", config=proxy.breaker.config)
    assert restored.state.reason == "loop_detected"
    assert restored.loop_detector.streaks["fingerprint"] == threshold - 1
    assert restored.state.in_flight_usd == 0
    restored.reset()
    assert post(proxy).split()[1] == b"200"


@pytest.mark.parametrize("warn_only", [False, True])
def test_trip_alert_once_per_admission(warn_only):
    proxy = server(max_loop=2, warn_only=warn_only)
    assert post(proxy).split()[1] == b"200"
    assert post(proxy).split()[1] == (b"200" if warn_only else b"429")
    assert proxy.breaker.tripped
    assert sorted(a.kind for e in load_events("audit") for a in e.alerts) == ["fuse_tripped", "loop_detected"]


@pytest.mark.parametrize("sequence,allowed", [("AAB", 3), ("AABA", 4), ("ABAB", 3), ("AAA", 2)])
def test_pending_loop_evidence_is_ordered(sequence, allowed):
    proxy = server(max_cost=0)
    results = [proxy._reserve(str(i), "gpt-5", 10, None, fp, "") for i, fp in enumerate(sequence)]
    assert sum(d.allowed for d in results) == allowed
    assert not proxy.breaker.loop_detector.streaks["fingerprint"]
    # An owner restart converts reservations to risk without replaying them
    # as completed fingerprint observations.
    proxy = server(max_cost=0)
    assert proxy.breaker.state.in_flight_usd == 0
    assert proxy.breaker.state.unsettled_risk_usd > 0
    assert not proxy.breaker.loop_detector.streaks["fingerprint"]


def test_partial_cache_evidence_survives_without_changing_baseline(drop_projection):
    proxy = server(trip_on_cache_avalanche=True, max_loop=0, max_cost=0)
    start = frame(type="message_start", message={"usage": {"input_tokens": 3000}})
    end = frame(type="message_stop")

    def send(wire):
        return post(proxy, wire, headers=SSE, path=MESSAGES,
                    body={"model": "claude-sonnet-4-5", "stream": True})

    send(start + frame(type="message_delta", usage={"cache_read_input_tokens": 9000}) + end)
    delta = frame(type="message_delta", usage={"output_tokens": 2})
    for tail in (b"", frame(type="ping"), delta[:-1], delta, delta + end[:-1]):
        send(start + tail)
        drop_projection("audit")
        br = CircuitBreaker.from_ledger("audit", config=proxy.breaker.config)
        event = load_events("audit")[-1]
        assert event.metering_status == "PARTIAL" and event.usage.input_tokens == 3000
        assert not event.alerts and not br.tripped
        assert br.state.unsettled_risk_usd >= .009
    send(start + frame(type="message_delta", usage={"output_tokens": 2}) + end)
    assert proxy.breaker.state.reason == "cache_avalanche"


def test_partial_writes_do_not_advance_rebuild_streak():
    proxy = server(max_loop=0, trip_on_cache_avalanche=True)
    wire = frame(type="message_start", message={"usage": {"cache_creation_input_tokens": 4000}})
    for _ in range(3):
        post(proxy, wire, path=MESSAGES, headers=SSE)
    assert not proxy.breaker.tripped
    assert not any(e.alerts for e in load_events("audit"))


def test_partial_prompt_price_can_exceed_completion_floor():
    proxy = server(max_cost=0)
    wire = frame(type="message_start", message={"usage": {"input_tokens": 200000}})
    post(proxy, wire, path=MESSAGES, headers=SSE, body={"model": "claude-sonnet-4-5", "max_tokens": 1})
    assert proxy.breaker.state.unsettled_risk_usd == .6
    assert proxy.breaker.total_cost == 0


@pytest.mark.parametrize("provider,path,container,counters", [
    (Provider.OPENAI, CHAT, "usage", dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)),
    (Provider.OPENAI, RESPONSES, "usage", dict(input_tokens=0, output_tokens=0)),
    (Provider.ANTHROPIC, MESSAGES, "usage", dict(input_tokens=0, output_tokens=0)),
    (Provider.GOOGLE, GEMINI, "usageMetadata", dict(promptTokenCount=0, candidatesTokenCount=0)),
    (Provider.GOOGLE, GEMINI, "usage_metadata", dict(prompt_token_count=0, candidates_token_count=0)),
])
@pytest.mark.parametrize("stream", [True, False])
def test_explicit_zero_vs_absent_or_invalid_usage(provider, path, container, counters, stream):
    def read(payload):
        if stream:
            if path == RESPONSES:
                wire = frame(type="response.completed", response=payload)
            elif path == MESSAGES:
                wire = frame(type="message_delta", **payload)
            else:
                wire = frame(**payload) + (DONE if path == CHAT else b"")
        else:
            wire = json.dumps(payload).encode()
        return meter(wire, path, provider, stream)

    valid = read({container: counters})
    assert valid.metering_status == "COMPLETE" and valid.cost.total_cost == 0
    bad = [None, {}, [], {"other": 0}]
    bad.extend({**counters, next(iter(counters)): v} for v in (False, None, "bad", -1, .1, math.inf))
    for payload in [{}] + [{container: value} for value in bad]:
        assert read(payload).metering_status != "COMPLETE", payload


def test_explicit_zero_releases_reservation():
    proxy = server(max_cost=.01)
    wire = b'{"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}'
    assert post(proxy, wire, path=CHAT).split()[1] == b"200"
    assert proxy.breaker.state.unsettled_risk_usd == 0
    assert post(proxy).split()[1] == b"200"


@pytest.mark.parametrize("provider,payload", [
    (Provider.OPENAI, {"usage": {"prompt_tokens_details": {"cached_tokens": 0}}}),
    (Provider.OPENAI, {"usage": {"input_tokens": 0, "total_tokens": 1}}),
    (Provider.GOOGLE, {"usageMetadata": {"promptTokenCount": 0, "totalTokenCount": 1}}),
    (Provider.GOOGLE, {"usage_metadata": {"prompt_token_count": 0, "total_token_count": -1}}),
])
def test_zero_needs_billing_evidence(provider, payload):
    event = meter(json.dumps(payload).encode(), provider=provider, sse=False)
    assert event.metering_status == "MISSING"


def test_opaque_headers_and_duplicate_fields():
    proxy = server()
    wire = b'{"usage":{"output_tokens":100}}'
    values = [b"caf\xe9", "上海".encode(), b"\x80\xff"]
    headers = [(b"X-Note", v) for v in values] + [(b"Connection", b"X-Hop"), (b"X-Hop", b"drop")]
    head, body = post(proxy, wire, headers=headers).split(b"\r\n\r\n", 1)
    assert head.split()[1] == b"200" and wire in body
    assert [h.split(b": ", 1)[1] for h in head.splitlines() if h.lower().startswith(b"x-note:")] == values
    assert b"x-hop" not in head.lower()
    assert proxy.breaker.total_cost == .001 and proxy.breaker.state.unsettled_risk_usd == 0


@pytest.mark.parametrize("path", [CHAT, MESSAGES, GEMINI])
@pytest.mark.parametrize("latched", [True, False])
def test_provider_error_contract(path, latched):
    proxy = server(max_cost=0 if latched else .000001, max_loop=2)
    if latched:
        for _ in range(2):
            proxy.breaker.record_event(RequestEvent(request_fingerprint="x"))
    head, body = post(proxy, path=path).split(b"\r\n\r\n")
    assert head.split()[1] == b"429" and b"x-should-retry: false" in head.lower()
    assert b"x-fusetap-tripped: " + str(latched).lower().encode() in head.lower()
    err = json.loads(body)["error"]
    assert err["reason"] == ("loop_detected" if latched else "budget_exceeded")
    assert err["message"] and err["session_id"] == "audit"
    if path == GEMINI:
        assert (err["code"], err["status"]) == (429, "RESOURCE_EXHAUSTED")
    else:
        assert err["type"] == err["code"] == "fusetap_circuit_open"


@pytest.mark.parametrize("path,field", [(CHAT, "prompt_tokens"), (RESPONSES, "input_tokens")])
def test_cumulative_usage_matches_final_json(path, field):
    for total in (1, 17, 4096):
        for read in (0, total // 2, total):
            write = (total - read) // 2
            details = dict(cached_tokens=read, cache_write_tokens=write)
            final = {field: total, field + "_details": details}
            snapshots = [{field: total // 2}, {field: total}, final]
            if path == CHAT:
                wire = b"".join(frame(usage=u) for u in snapshots) + DONE
            else:
                wire = b"".join(frame(type="response.in_progress", response={"usage": u})
                                for u in snapshots[:-1]) + frame(type="response.completed", response={"usage": final})
            event = meter(wire, path)
            assert event.metering_status == "COMPLETE"
            assert event.usage == extract_usage_from_openai(final)
            assert (event.usage.total_prompt_tokens, event.usage.cache_creation_tokens) == (total, write)


@pytest.mark.parametrize("short,long", [(3000, 4000), (0, 7000), (7000, 0), (0, 0)])
def test_openai_write_lifetimes(short, long):
    price = PricingEngine(load_env=False, overrides={"m": dict(input=1, cache_read=.1, cache_write=1.25)})
    details = dict(cached_tokens=4000, cache_write_tokens=short + long,
                   cache_write_tokens_details=dict(ttl_30m_tokens=short, ttl_12h_tokens=long))
    usage = extract_usage_from_openai(dict(input_tokens=12000, input_tokens_details=details))
    assert (usage.input_tokens, usage.cache_creation_tokens) == (8000 - short - long, short + long)
    assert usage.total_prompt_tokens == 12000
    assert UsageRecord.from_dict(usage.to_dict()) == usage
    expected = (usage.input_tokens + 400 + short * 1.25 + long * 2.5) / 1e6
    for count, combined in enumerate([usage.merge_max(usage), usage + usage], 1):
        cost = price.with_multiplier(2).calculate("m", combined)
        assert cost.total_cost == pytest.approx(expected * count * 2)
        assert cost.cache_savings == pytest.approx((.012 - expected) * count * 2)


@pytest.mark.parametrize("snake", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_gemini_usage_aliases_and_disjoint_counters(snake, wrapped):
    names = (["prompt_token_count", "cached_content_token_count", "tool_use_prompt_token_count",
              "candidates_token_count", "thoughts_token_count", "total_token_count"] if snake else
             ["promptTokenCount", "cachedContentTokenCount", "toolUsePromptTokenCount",
              "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount"])

    def obj(values):
        item = {"usage_metadata" if snake else "usageMetadata": dict(zip(names, values))}
        return {"response": item} if wrapped else item

    payload = obj([100, 40, 60, 9, 1, 170])
    expected = UsageRecord(input_tokens=120, cache_read_tokens=40, output_tokens=10, reasoning_tokens=1)
    assert extract_usage_from_google(payload) == expected
    for parts in ([payload], [obj([100, 0, 0, 2]), payload],
                  [obj([100, 40, 0, 9]), obj([0, 0, 60, 0, 1])]):
        for sse, data in [(True, b"".join(frame(**p) for p in parts)),
                          (False, json.dumps(parts if len(parts) > 1 else payload).encode())]:
            event = meter(data, GEMINI, Provider.GOOGLE, sse)
            assert event.metering_status == "COMPLETE" and event.usage == expected


@pytest.mark.parametrize("usage", [
    dict(prompt_tokens=500, completion_tokens=50, prompt_tokens_details=dict(cached_tokens=600), total_tokens=550),
    dict(input_tokens=500, input_tokens_details=dict(cached_tokens=501)),
    dict(input_tokens=500, input_tokens_details=dict(cached_tokens=400, cache_write_tokens=101)),
    dict(input_tokens=500, output_tokens=4, total_tokens=503),
    dict(input_tokens=500, output_tokens=4, output_tokens_details=dict(reasoning_tokens=5)),
    dict(prompt_tokens=500, completion_tokens=4, completion_tokens_details=dict(reasoning_tokens=5)),
    dict(input_tokens=500, input_tokens_details=dict(cache_write_tokens=10, cache_write_tokens_details={
        "ttl_30m_tokens": 10, "ttl_12h_tokens": 1})),
    dict(input_tokens=500, input_tokens_details=dict(cached_tokens=-1)),
])
def test_impossible_openai_counters_never_settle(usage):
    for event in [meter(json.dumps({"usage": usage}).encode(), sse=False),
                  meter(frame(usage=usage) + DONE),
                  meter(frame(type="response.completed", response={"usage": usage}), RESPONSES)]:
        assert event.metering_status != "COMPLETE" and event.cost.total_cost == 0
    relay = meter(frame(usage=dict(prompt_tokens=10, cache_read_input_tokens=1000)) + DONE)
    assert relay.metering_status == "COMPLETE" and relay.usage.total_prompt_tokens == 1010


def test_prior_totals_do_not_mask_invalid_final_subsets():
    prior = frame(usage={"prompt_tokens": 500, "completion_tokens": 100})
    for invalid in (dict(prompt_tokens=50, prompt_tokens_details={"cached_tokens": 51}),
                    dict(completion_tokens=9, completion_tokens_details={"reasoning_tokens": 10})):
        event = meter(prior + frame(usage=invalid) + DONE)
        assert event.metering_status == "PARTIAL" and event.cost.total_cost == 0
        assert event.usage.total_tokens == 600


def test_late_split_only_counters():
    wire = (frame(usage={"input_tokens": 1000, "output_tokens": 100})
            + frame(usage={"input_tokens_details": {"cached_tokens": 500, "cache_write_tokens": 100}})
            + frame(usage={"output_tokens_details": {"reasoning_tokens": 10}}) + DONE)
    event = meter(wire)
    assert event.metering_status == "COMPLETE"
    assert event.usage == UsageRecord(400, 100, 500, 100, reasoning_tokens=10)


@pytest.mark.parametrize("ending", [b"\n", b"\r", b"\r\n"])
def test_sse_dispatch_only_complete_events(ending):
    usage = frame(usage={"prompt_tokens": 50}, model="上海").replace(b"\n", ending)
    done = DONE.replace(b"\n", ending)
    for bom in (b"", b"\xef\xbb\xbf"):
        for tail in (b"", done, b"data: \xff", frame(usage={"prompt_tokens": 5000})):
            event = meter(bom + usage + done + tail)
            assert event.metering_status == "COMPLETE" and event.usage.input_tokens == 50
        for n in range(len(done) - len(ending) + 1):
            event = meter(bom + usage + done[:n])
            assert event.metering_status == "PARTIAL" and event.usage.input_tokens == 50
        assert meter(bom + usage[:-len(ending)]).usage.is_empty


def test_after_response_completed_is_ignored():
    first = frame(type="response.completed", response={"usage": {"output_tokens": 10}})
    second = frame(type="response.completed", response={"usage": {"output_tokens": 100}})
    event = meter(first + second, RESPONSES)
    assert event.metering_status == "COMPLETE" and event.usage.output_tokens == 10
    other_end = frame(usage={"prompt_tokens": 20}) + frame(type="message_stop")
    assert meter(other_end).metering_status == "PARTIAL"


def test_fragmented_bom_and_terminator_are_relayed_verbatim():
    import httpx

    wire = b"\xef\xbb\xbf" + frame(usage={"prompt_tokens": 50}, model="上海") + DONE + b"data: \xff"
    proxy = server()

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i in range(len(wire)):
                yield wire[i:i + 1]

    async def run():
        async def upstream(req):
            return httpx.Response(200, headers=SSE, stream=Bytes())

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as proxy.client:
            return await request(proxy, CHAT)

    body = asyncio.run(run()).split(b"\r\n\r\n", 1)[1]
    assert body == b"".join(b"1\r\n" + wire[i:i + 1] + b"\r\n" for i in range(len(wire))) + b"0\r\n\r\n"
    event, = load_events("audit")
    assert event.metering_status == "COMPLETE" and event.usage.input_tokens == 50


@pytest.mark.parametrize("sse", [True, False])
def test_gzip_members_all_byte_boundaries(sse):
    payload = dict(usage={"prompt_tokens": 50}, model="上海")
    data = frame(**payload) + DONE if sse else json.dumps(payload, ensure_ascii=False).encode()
    for i in range(len(data) + 1):
        raw = gzip.compress(data[:i]) + gzip.compress(b"") + gzip.compress(data[i:])
        event = meter(raw, sse=sse, encoding="gzip")
        assert event.metering_status == "COMPLETE" and event.usage.input_tokens == 50
        assert _decode(raw, "gzip", len(data)) == data
        with pytest.raises(ValueError):
            _decode(raw, "gzip", len(data) - 1)
    for bad in (raw[:-1], raw + b"garbage", raw + b"\x1f"):
        assert meter(bad, sse=sse, encoding="gzip").metering_status == "MISSING"
    with pytest.raises(ValueError):
        _decode(zlib.compress(data) + zlib.compress(b"extra"), "deflate")


@pytest.mark.parametrize("prompt", [199999, 200000, 200001])
@pytest.mark.parametrize("cached", [0, 30000, 199999])
def test_gemini_pro_prompt_tier(prompt, cached):
    model = "models/gemini-2.5-pro"
    inp, out, read = (1.25, 10, .125) if prompt <= 200000 else (2.5, 15, .25)
    usage = UsageRecord(prompt - cached, 1000, cached, reasoning_tokens=999)
    cost = ENGINE.calculate(model, usage)
    assert cost.total_cost == pytest.approx(((prompt - cached) * inp + cached * read + 1000 * out) / 1e6)
    assert cost.cache_savings == pytest.approx(cached * (inp - read) / 1e6)
    assert ENGINE.estimate_cost(model, prompt, 1000) == pytest.approx((prompt * inp + 1000 * out) / 1e6)
    assert ENGINE.cache_miss_cost(model, prompt) == pytest.approx(prompt * (inp - read) / 1e6)
    monitor = PrefixMonitor(ENGINE)
    monitor.observe(RequestEvent(model=model, usage=UsageRecord(cache_read_tokens=5000)), {"system": "a"})
    cold = RequestEvent(model=model, usage=UsageRecord(input_tokens=prompt))
    monitor.observe(cold, {"system": "b"})
    assert cold.prefix_diff["wasted_usd"] == pytest.approx(5000 * (inp - read) / 1e6)


def test_long_prompt_reservation_and_override():
    br = CircuitBreaker("tier", engine=ENGINE)
    br.reserve_estimated("r", "gemini-2.5-pro", 200001, 1000)
    assert br.state.in_flight_usd == pytest.approx(.5150025)
    custom = PricingEngine(load_env=False, overrides={"gemini-2.5-pro": {"input": 7, "multiplier": 2}})
    assert custom.estimate_cost("gemini-2.5-pro", 1_000_000) == pytest.approx(14)


@pytest.mark.parametrize("name,key,inp,out,read", [
    ("openai/gpt-5.4-2026-03-05", "gpt-5-4", 2.5, 15, .25),
    ("claude-opus-4-7", "claude-opus-4-7", 5, 25, .50),
    ("gemini-3-pro-preview", "gemini-3-pro", 2, 12, .2),
])
def test_exact_and_unknown_revisions(name, key, inp, out, read):
    resolved, pricing, fallback = ENGINE.resolve(name)
    assert resolved == key and not fallback
    assert (pricing.input, pricing.output, pricing.cache_read) == (inp, out, read)
    for suffix in ("-99", ".77", "-2-unstable", "-ultra", "-unlisted-mini"):
        assert ENGINE.resolve(key + suffix)[2]
    for unknown in ("gpt-5.99", "claude-opus-4-99", "gpt-5-large", "gpt-5.4-mini"):
        assert ENGINE.resolve(unknown)[2]


@pytest.mark.parametrize("bad", [-1, -math.inf, math.inf, math.nan, 1.5, True, pytest.param(10**400, id="huge")])
def test_public_pricing_rejects_invalid_counts(bad):
    for field in UsageRecord().to_dict():
        with pytest.raises(ValueError):
            calculate_cost("gpt-5", UsageRecord(**{field: bad}), ENGINE)
    for args in ((bad, 1), (1, bad)):
        with pytest.raises(ValueError):
            ENGINE.estimate_cost("gpt-5", *args)
    with pytest.raises(ValueError):
        ENGINE.cache_miss_cost("gpt-5", bad)
    assert ENGINE.estimate_cost("gpt-5", 0, 0) == 0


@pytest.mark.parametrize("bad", [-1, math.inf, math.nan, pytest.param(10**400, id="huge")])
def test_invalid_overrides_are_atomic(bad):
    price = PricingEngine(load_env=False)
    before = (price.multiplier, price.default, dict(price.table))
    for key in ("input", "output", "cache_read", "cache_write", "multiplier"):
        with pytest.raises(ValueError):
            price.apply_overrides({"multiplier": 2, "default": {"output": 7},
                                   "models": {"new": {"input": 1}, "gpt-5": {key: bad}}})
        assert before == (price.multiplier, price.default, price.table)
    for overrides in ({"default": {"input": bad}}, {"multiplier": bad}, {"multiplier": 0}):
        with pytest.raises(ValueError):
            price.apply_overrides(overrides)
        assert before == (price.multiplier, price.default, price.table)


def test_price_overflow_never_returns_nonfinite_cost():
    price = PricingEngine(load_env=False, multiplier=1e200, overrides={"x": {"input": 1e200}})
    with pytest.raises(ValueError):
        price.estimate_cost("x", 1)


def prefix_diff(before, after, gap=1):
    monitor = PrefixMonitor(ENGINE)
    for t, reads, body in [(1, 8000, before), (1 + gap, 0, after)]:
        event = RequestEvent(provider=Provider.ANTHROPIC, timestamp=t, usage=UsageRecord(10000 - reads, 0, reads))
        monitor.observe(event, body)
    return event.prefix_diff


@pytest.mark.parametrize("ttl,seconds", [("5m", 300), ("1h", 3600)])
def test_top_level_and_nested_ttl(ttl, seconds):
    block = dict(cache_control={"type": "ephemeral", "ttl": ttl})
    for body in (block, {"system": [block]}, {"messages": [{"role": "user", "content": [block]}]},
                 {"tools": [dict(name="read", **block)]}):
        for gap in (seconds - 1, seconds, seconds + 1):
            assert prefix_diff(body, body, gap).get("cause") == ("ttl_expired" if gap >= seconds else None)


@pytest.mark.parametrize("field", ["messages", "input", "contents"])
def test_ordered_message_prefix(field):
    messages = [dict(role=role, content="text") for role in ("developer", "system", "user", "assistant")]
    before = {field: messages}
    for order in permutations(messages):
        if list(order) != messages:
            assert prefix_diff(before, {field: list(order)})
    for role in ("user", "assistant", "developer", "system"):
        assert not prefix_diff(before, {field: messages + [{"role": role, "content": "more"}]})


def test_receipt_shares_use_confirmed_nanodollars():
    model = "gemini-2.0-flash-lite"
    usage = UsageRecord(cache_read_tokens=1)
    event = RequestEvent(model=model, usage=usage, cost=ENGINE.calculate(model, usage))
    summary = summarize_events("s", [event] * 1000)
    assert summary.total_cost_usd == 19000 / NANO
    for width in (44, 60, 80):
        table = render_receipt(summary, width=width).split("MODEL BREAKDOWN")[1].split("TOKEN & COST")[0]
        assert "100.0%" in table
    assert round(summary.model_breakdown[model]["cost_usd"] * NANO) == 19000
    second = RequestEvent(model="gpt-5", cost=ENGINE.calculate("gpt-5", UsageRecord(input_tokens=8)))
    mixed = summarize_events("s", [event] * 1000 + [second])
    assert sum(round(m["cost_usd"] * NANO) for m in mixed.model_breakdown.values()) == round(mixed.total_cost_usd * NANO)
    assert "65.5%" in render_receipt(mixed)
    serialized = summary.to_dict()
    # Summary JSON round-trips the original USD floats. Compare ledger units.
    assert SessionSummary.from_dict(serialized) == summary
    assert round(serialized["model_breakdown"][model]["cost_usd"] * NANO) == round(serialized["total_cost_usd"] * NANO)


@pytest.mark.parametrize("status", ["MISSING", "PARTIAL"])
def test_zero_risk_still_signals_missing_evidence(status):
    br = CircuitBreaker("audit")
    br.record_event(RequestEvent(request_id="r", metering_status=status))
    summary = summarize_session("audit")
    assert summary.fuse_state.unsettled_risk_usd == 0
    for render in (render_status, render_receipt):
        assert "METERING DEGRADED" in render(summary)
    summary.counts["unsettled"] = 0
    for render in (render_status, render_receipt):
        assert "METERING DEGRADED" not in render(summary)


def test_active_reset_requires_explicit_valid_state():
    runtime = json.dumps(dict(port=1234, token="dummy"))
    with patch("fusetap.control.ownership", return_value=nullcontext(False)), \
            patch("pathlib.Path.read_text", return_value=runtime), patch("http.client.HTTPConnection") as conn:
        response = conn.return_value.getresponse.return_value
        response.status = 200
        valid = FuseState("audit", reset_count=1, last_reset_at=123, updated_at=123).to_dict()
        for state in ({"session_id": "audit"}, dict(valid, tripped=""), dict(valid, reset_count=True),
                      dict(valid, reset_count=-1), dict(valid, last_reset_at=None),
                      dict(valid, last_reset_at=math.inf), dict(valid, session_id="other")):
            response.read.return_value = json.dumps({"state": state}).encode()
            with pytest.raises(RuntimeError):
                reset_session("audit", None)
        response.read.return_value = json.dumps({"state": valid}).encode()
        assert reset_session("audit", None).reset_count == 1
