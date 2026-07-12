"""GLM-5.2 tool-calling support for the colibri OpenAI gateway.

GLM-5.2 has native function-calling special tokens (verified in tokenizer.json):
  <tool_call> </tool_call>   the assistant's call block
  <tool_response> </tool_response>  a tool result, delivered after <|observation|>
  <|observation|>            role marker for tool output (an engine stop token)

Native call syntax (GLM-4.5/4.6/5.2 lineage):
    <tool_call>FUNCTION_NAME
    <arg_key>KEY</arg_key>
    <arg_value>VALUE</arg_value>
    ...
    </tool_call>

This module renders OpenAI tools[]/tool_calls/tool-role messages into that
format and parses the model's <tool_call> blocks back into OpenAI tool_calls.
Pure stdlib. The parser is deliberately tolerant: it accepts the native
arg_key/arg_value form and, as a fallback, a JSON object body.
"""
import hashlib
import json
import re

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
# The engine already stops on <|observation|> (id 154829); after a call the
# model emits </tool_call> and then either stops or waits for observation.

_SYSTEM_TOOLS_HEADER = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n{signatures}\n</tools>\n\n"
    "For each function call, return the name and arguments within the following format:\n"
    "<tool_call>FUNCTION_NAME\n<arg_key>ARG_NAME</arg_key>\n<arg_value>ARG_VALUE</arg_value>\n</tool_call>"
)


def _normalize_tools(tools):
    """OpenAI tools[] (each {"type":"function","function":{...}}) -> function dicts."""
    out = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t["function"])
        elif isinstance(t, dict) and "name" in t:      # tolerate a bare function object
            out.append(t)
    return out


def render_tools_system(tools):
    """Build the GLM system block that advertises the available functions."""
    fns = _normalize_tools(tools)
    if not fns:
        return ""
    signatures = "\n".join(json.dumps(fn, ensure_ascii=False) for fn in fns)
    return _SYSTEM_TOOLS_HEADER.format(signatures=signatures)


def render_assistant_tool_calls(tool_calls):
    """OpenAI assistant tool_calls -> GLM <tool_call> blocks for history replay."""
    blocks = []
    for call in tool_calls or []:
        fn = call.get("function", {}) if isinstance(call, dict) else {}
        name = fn.get("name", "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (json.JSONDecodeError, TypeError):
            args = {}
        lines = [f"{TOOL_CALL_OPEN}{name}"]
        for key, value in args.items():
            sval = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            lines.append(f"<arg_key>{key}</arg_key>")
            lines.append(f"<arg_value>{sval}</arg_value>")
        lines.append(TOOL_CALL_CLOSE)
        blocks.append("\n".join(lines))
    return "".join(blocks)


def render_tool_result(text):
    """A tool/function result -> GLM observation turn."""
    return f"<|observation|><tool_response>\n{text}\n</tool_response>"


# Closing tags survive int4 quantization; opening tags (<arg_key>/<arg_value>)
# often do NOT -- at int4 the model mangles them to the wrong tag or drops them,
# e.g. it emits  <tool_call>get_weather</arg_value>city</arg_key>
# New Orleans</arg_value></tool_call>  where <arg_key>/<arg_value> should open.
# The structure (name, key-before-</arg_key>, value-before-</arg_value>) is
# intact, so we anchor on the surviving CLOSE tags and ignore openings.
_CLOSE_RE = re.compile(r"</arg_key>|</arg_value>")
_STRIP_TAGS = re.compile(r"<[^>]*>")
_NAME_STOP = re.compile(r"[\n<]")


def _coerce(value):
    """Best-effort typing of an arg_value string (numbers/bools/JSON, else str)."""
    v = value.strip()
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


def _parse_args(rest):
    """Pair keys/values by walking the surviving close tags in encounter order.

    Text before each </arg_key> is a key, before each </arg_value> a value;
    residual tags are stripped, empty segments skipped, keys zip to values.
    Falls back to a JSON object body if no close tags are present.
    """
    keys, values, last = [], [], 0
    for m in _CLOSE_RE.finditer(rest):
        seg = _STRIP_TAGS.sub("", rest[last:m.start()]).strip()
        last = m.end()
        if not seg:
            continue
        (keys if m.group() == "</arg_key>" else values).append(seg)
    if keys or values:
        args = {}
        for i, key in enumerate(keys):
            args[key] = _coerce(values[i]) if i < len(values) else ""
        return args
    try:                                                # fallback: JSON body
        loaded = json.loads(_STRIP_TAGS.sub("", rest).strip())
        return loaded if isinstance(loaded, dict) else {}
    except (json.JSONDecodeError, ValueError):
        return {}


def parse_tool_calls(text):
    """Extract GLM tool-call blocks. Returns (clean_text, tool_calls_or_None).

    clean_text is the assistant prose with the call blocks removed. tool_calls
    is OpenAI-shaped, or None if the model emitted no call.
    """
    if TOOL_CALL_OPEN not in text:
        return text, None
    calls = []
    # non-greedy up to the close tag; also handle a missing close at EOS
    pattern = re.compile(re.escape(TOOL_CALL_OPEN) + r"(.*?)(?:" + re.escape(TOOL_CALL_CLOSE) + r"|$)", re.DOTALL)
    for idx, m in enumerate(pattern.finditer(text)):
        body = m.group(1)
        stop = _NAME_STOP.search(body)
        name = (body if stop is None else body[:stop.start()]).strip()
        rest = "" if stop is None else body[stop.start():]
        args = _parse_args(rest)
        if not name:
            continue
        digest = hashlib.sha1((name + json.dumps(args, sort_keys=True)).encode()).hexdigest()[:12]
        calls.append({
            "id": f"call_{idx}_{digest}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    clean = pattern.sub("", text).strip()
    return clean, (calls or None)
