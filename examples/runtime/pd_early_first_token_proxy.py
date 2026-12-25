"""Single-pair PD Chat/Completion streaming with optional early prefill text."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import secrets
import uuid
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web


TEXT_FIELDS = ("reasoning_content", "content")
CHAT_PATH = "/v1/chat/completions"
COMPLETION_PATH = "/v1/completions"
EARLY_FIRST_TOKEN_ENV = "SGLANG_PD_EXPERIMENTAL_EARLY_FIRST_TOKEN"
logger = logging.getLogger(__name__)


async def events(response):
    if not response.ok:
        message = (await response.text())[:500]
        raise RuntimeError(f"upstream {response.url.port}: {response.status} {message}")
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(f"upstream {response.url.port} SSE error: {event['error']}")
        yield event
    raise RuntimeError(f"upstream {response.url.port} missing SSE terminator")


def choice_delta(choice, chat):
    return (choice.get("delta") or {}) if chat else choice


async def drain_prefill(session, endpoint, payload, first, chat, fields):
    try:
        async with session.post(endpoint, json=payload) as response:
            async for event in events(response):
                if first is None or first.done():
                    continue
                choices = event.get("choices") or []
                if len(choices) != 1 or choices[0].get("finish_reason") is not None:
                    continue
                delta = choice_delta(choices[0], chat)
                visible = [(name, delta[name]) for name in fields if delta.get(name)]
                if len(visible) == 1 and not delta.get("tool_calls"):
                    first.set_result((event, *visible[0]))
    finally:
        if first is not None and not first.done():
            first.set_result(None)


async def completions(request):
    payload = await request.json()
    if not payload.get("stream") or payload.get("n", 1) != 1 or payload.get("logprobs"):
        raise web.HTTPBadRequest(
            text="PD streaming requires stream=true, n=1 and no logprobs."
        )
    options = request.app["options"]
    chat = request.path == CHAT_PATH
    fields = TEXT_FIELDS if chat else ("text",)
    mode = "early" if request.app["early_enabled"] else "control"
    suffix = uuid.uuid4().hex
    room = secrets.randbits(62) or 1
    payload.update(
        rid=f"pd-{mode}-probe-{suffix}",
        bootstrap_room=room,
        bootstrap_host=options.bootstrap_host,
        bootstrap_port=options.bootstrap_port,
    )
    session = request.app["session"]
    first = asyncio.get_running_loop().create_future() if mode == "early" else None
    prefill_url = options.prefill_url.rstrip("/") + request.path
    decode_url = options.decode_url.rstrip("/") + request.path
    prefill_task = asyncio.create_task(
        drain_prefill(session, prefill_url, payload, first, chat, fields)
    )
    decode_task = asyncio.ensure_future(session.post(decode_url, json=payload))
    early_sent = False
    stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    upstream_text = {field: hashlib.sha256() for field in fields}
    forwarded_text = {field: hashlib.sha256() for field in fields}

    async def write(event):
        if not stream.prepared:
            await stream.prepare(request)
        event["id"] = f"{'chatcmpl' if chat else 'cmpl'}-pd-probe-{suffix}"
        await stream.write(b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n\n")
        for choice in event.get("choices") or []:
            delta = choice_delta(choice, chat)
            for field in fields:
                if delta.get(field):
                    forwarded_text[field].update(delta[field].encode())

    try:
        field, remaining = None, ""
        if first is not None:
            result = await first
            if result is not None:
                event, field, remaining = result
                if chat:
                    event["choices"][0]["delta"] = {"role": "assistant", field: remaining}
                else:
                    # D supplies authoritative usage and extensions for the full request.
                    event = {"object": "text_completion", "created": event.get("created"),
                             "model": event.get("model"),
                             "choices": [{"index": 0, "text": remaining, "finish_reason": None}]}
                await write(event)
                early_sent = True

        await prefill_task
        response = await decode_task
        async for event in events(response):
            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                delta = choice_delta(choice, chat)
                for key in fields:
                    if delta.get(key):
                        upstream_text[key].update(delta[key].encode())
                if early_sent and chat:
                    delta.pop("role", None)
                if remaining:
                    text = delta.get(field) or ""
                    if text.startswith(remaining):
                        delta[field] = text[len(remaining):]
                        remaining = ""
                    elif remaining.startswith(text):
                        delta[field] = ""
                        remaining = remaining[len(text):]
                    else:
                        raise RuntimeError("P text differs from D prefix")
                    if any(delta.get(key) for key in (*fields, "tool_calls")) and remaining:
                        raise RuntimeError("D produced a different delta before completing the P prefix")
                visible = any(delta.values()) if chat else bool(delta.get("text"))
                if early_sent and not visible and not choice.get("finish_reason") and not event.get("usage"):
                    continue
            await write(event)
        text_matches_d = all(
            upstream_text[key].digest() == forwarded_text[key].digest()
            for key in fields
        )
        if remaining or not text_matches_d:
            raise RuntimeError("forwarded text differs from D output")
        await stream.write(b"data: [DONE]\n\n")
        await stream.write_eof()
        if not chat or options.metrics_snapshot_dir:
            logger.info("PD completion room=%s early_sent=%s text_matches_d=%s", room, early_sent, text_matches_d)
        return stream
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        logger.warning("PD stream failed (room=%s): %s", room, message)
        if not stream.prepared:
            return web.json_response({"error": {"message": message}}, status=502)
        if not isinstance(exc, ConnectionError):
            await stream.write(b"data: " + json.dumps({"error": {"message": message}}).encode() + b"\n\n")
            await stream.write_eof()
        return stream
    finally:
        for task in (prefill_task, decode_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(prefill_task, decode_task, return_exceptions=True)
        if not decode_task.cancelled() and decode_task.exception() is None:
            decode_task.result().close()


async def health(_request):
    return web.Response(text="OK")


async def flush_cache(request):
    options = request.app["options"]
    session = request.app["session"]

    async def flush(worker):
        try:
            async with session.post(worker.rstrip("/") + "/flush_cache", params=request.query) as response:
                text = await response.text()
                if not response.ok or "Cache flushed." not in text.splitlines():
                    return f"{worker}: HTTP {response.status} {text.strip()}"
        except Exception as exc:
            return f"{worker}: {exc}"
        return None

    results = await asyncio.gather(flush(options.prefill_url), flush(options.decode_url))
    failures = [result for result in results if result is not None]
    if failures:
        raise web.HTTPServiceUnavailable(text="\n".join(failures))
    if options.metrics_snapshot_dir:
        try:
            async with session.get(options.prefill_url.rstrip("/") + "/metrics", timeout=15) as response:
                response.raise_for_status()
                metrics = await response.read()
        except Exception as exc:
            raise web.HTTPServiceUnavailable(text=f"Prefill metrics snapshot failed: {exc}") from exc
        request.app["metrics_snapshot_count"] += 1
        index = request.app["metrics_snapshot_count"]
        (options.metrics_snapshot_dir / f"prefill-metrics-after-flush-{index}.prom").write_bytes(metrics)
    logger.info("P and D caches flushed")
    return web.Response(text="Cache flushed.\n")


async def upstream_session(app):
    async with ClientSession(timeout=ClientTimeout(total=app["options"].timeout)) as session:
        app["session"] = session
        yield


def create_app(options, early_enabled):
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.update(options=options, early_enabled=early_enabled)
    if options.metrics_snapshot_dir:
        app["metrics_snapshot_count"] = 0
    app.cleanup_ctx.append(upstream_session)
    app.router.add_get("/health", health)
    app.router.add_post(CHAT_PATH, completions)
    app.router.add_post(COMPLETION_PATH, completions)
    app.router.add_post("/flush_cache", flush_cache)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30002)
    parser.add_argument("--prefill-url", default="http://127.0.0.1:10015")
    parser.add_argument("--decode-url", default="http://127.0.0.1:10016")
    parser.add_argument("--bootstrap-host", default="127.0.0.1")
    parser.add_argument("--bootstrap-port", type=int, default=8998)
    parser.add_argument("--timeout", type=float, default=240, help="Upstream timeout in seconds")
    parser.add_argument("--metrics-snapshot-dir", type=Path)
    options = parser.parse_args()
    early_enabled = os.environ.get(EARLY_FIRST_TOKEN_ENV, "").strip().lower() in {
        "true", "1", "yes", "y",
    }
    logging.basicConfig(level=logging.INFO)
    logger.info("Early prefill text delivery is %s", "enabled" if early_enabled else "disabled")
    web.run_app(
        create_app(options, early_enabled),
        host=options.host,
        port=options.port,
        handler_cancellation=True,
        access_log=None,
    )


if __name__ == "__main__":
    main()
