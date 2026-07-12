#!/usr/bin/env python3
"""Anthropic Messages API -> colibri OpenAI gateway proxy.

Lets Claude Code (which speaks the Anthropic /v1/messages protocol) drive a
local GLM-5.2 served by `coli serve`. Pure stdlib. Point Claude Code at it:

    ANTHROPIC_BASE_URL=http://127.0.0.1:8201 \
    ANTHROPIC_API_KEY=local \
    ANTHROPIC_MODEL=glm-5.2-colibri \
    claude

Translation:
  Anthropic system (str|blocks)          -> OpenAI system message
  Anthropic messages (text/tool_use/
    tool_result content blocks)          -> OpenAI messages (+ tool_calls / role:tool)
  Anthropic tools [{name,input_schema}]  -> OpenAI tools [{type:function,function:{...}}]
  OpenAI tool_calls / content            -> Anthropic content blocks + stop_reason

Non-streaming upstream (tool parsing needs the whole reply); if the client
asked for stream=true we replay the finished result as Anthropic SSE events.
"""
import argparse
import json
import os
import sys
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("COLI_UPSTREAM", "http://127.0.0.1:8200/v1/chat/completions")
UPSTREAM_KEY = os.environ.get("COLI_API_KEY", "local-secret")
MODEL_ID = os.environ.get("COLI_MODEL_ID", "glm-5.2-colibri")
MAX_TOKENS_CAP = int(os.environ.get("COLI_MAX_TOKENS", "1024"))


def _text_from_blocks(content):
    """Anthropic content (str or list of blocks) -> plain text (text blocks only)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content
                       if isinstance(b, dict) and b.get("type") == "text")
    return ""


def anthropic_to_openai(body):
    """Translate an Anthropic /v1/messages request into an OpenAI chat request."""
    messages = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _text_from_blocks(system)})

    for msg in body.get("messages", []):
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        # content is a list of blocks
        text_parts, tool_calls, tool_results = [], [], []
        for block in content or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block.get("id", "call_" + uuid.uuid4().hex[:8]),
                    "type": "function",
                    "function": {"name": block.get("name", ""),
                                 "arguments": json.dumps(block.get("input", {}), ensure_ascii=False)},
                })
            elif btype == "tool_result":
                out = block.get("content")
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": _text_from_blocks(out) if not isinstance(out, str) else out,
                })
        if role == "assistant":
            m = {"role": "assistant", "content": "".join(text_parts) or None}
            if tool_calls:
                m["tool_calls"] = tool_calls
            messages.append(m)
        else:  # user turn: text first, then any tool_result messages
            if text_parts:
                messages.append({"role": "user", "content": "".join(text_parts)})
            messages.extend(tool_results)

    out = {"model": MODEL_ID, "messages": messages, "stream": False,
           "max_tokens": min(int(body.get("max_tokens", 1024) or 1024), MAX_TOKENS_CAP)}
    if body.get("temperature") is not None:
        out["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        out["top_p"] = body["top_p"]
    tools = body.get("tools")
    if tools:
        out["tools"] = [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("input_schema", {"type": "object", "properties": {}})}}
            for t in tools if isinstance(t, dict) and "name" in t]
    return out


def openai_to_anthropic(resp, model):
    """Translate an OpenAI chat completion into an Anthropic /v1/messages response."""
    choice = (resp.get("choices") or [{}])[0]
    message = choice.get("message", {})
    blocks = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (json.JSONDecodeError, TypeError):
            args = {}
        blocks.append({"type": "tool_use", "id": call.get("id", "call_" + uuid.uuid4().hex[:8]),
                       "name": fn.get("name", ""), "input": args})
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    finish = choice.get("finish_reason")
    stop_reason = {"tool_calls": "tool_use", "length": "max_tokens"}.get(finish, "end_turn")
    usage = resp.get("usage", {})
    return {
        "id": "msg_" + uuid.uuid4().hex,
        "type": "message", "role": "assistant", "model": model,
        "content": blocks, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                  "output_tokens": usage.get("completion_tokens", 0)},
    }


def call_upstream(payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(UPSTREAM, data=data, method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {UPSTREAM_KEY}"})
    with urllib.request.urlopen(req, timeout=14400) as r:   # 4h: cold 744B is slow
        return json.loads(r.read())


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        sys.stderr.write("[proxy] " + (a[0] % a[1:] if a else "") + "\n")

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "upstream": UPSTREAM})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/v1/messages"):
            self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": self.path}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"type": "error", "error": {"type": "invalid_request_error",
                       "message": "bad JSON"}})
            return
        stream = bool(body.get("stream"))
        model = body.get("model", MODEL_ID)
        try:
            oai = anthropic_to_openai(body)
            resp = call_upstream(oai)
            result = openai_to_anthropic(resp, model)
        except urllib.error.HTTPError as e:
            self._json(e.code, {"type": "error", "error": {"type": "api_error",
                       "message": e.read().decode("utf-8", "replace")[:500]}})
            return
        except Exception as e:
            self._json(502, {"type": "error", "error": {"type": "api_error", "message": str(e)[:500]}})
            return

        if not stream:
            self._json(200, result)
            return

        # Replay the completed result as Anthropic SSE (Claude Code accepts this).
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        mid = result["id"]
        self.wfile.write(sse("message_start", {"type": "message_start", "message": {
            **result, "content": [], "stop_reason": None,
            "usage": {"input_tokens": result["usage"]["input_tokens"], "output_tokens": 0}}}))
        for i, block in enumerate(result["content"]):
            self.wfile.write(sse("content_block_start",
                {"type": "content_block_start", "index": i, "content_block":
                 block if block["type"] != "text" else {"type": "text", "text": ""}}))
            if block["type"] == "text" and block["text"]:
                self.wfile.write(sse("content_block_delta", {"type": "content_block_delta",
                    "index": i, "delta": {"type": "text_delta", "text": block["text"]}}))
            self.wfile.write(sse("content_block_stop", {"type": "content_block_stop", "index": i}))
        self.wfile.write(sse("message_delta", {"type": "message_delta",
            "delta": {"stop_reason": result["stop_reason"], "stop_sequence": None},
            "usage": {"output_tokens": result["usage"]["output_tokens"]}}))
        self.wfile.write(sse("message_stop", {"type": "message_stop"}))
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8201)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Anthropic->colibri proxy on http://{args.host}:{args.port}/v1/messages "
          f"-> {UPSTREAM}", file=sys.stderr)
    server.serve_forever()


if __name__ == "__main__":
    main()
