"""Tests for GLM-5.2 tool-calling render/parse (coli_tools.py)."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import coli_tools


class RenderTools(unittest.TestCase):
    def test_system_block_lists_functions(self):
        tools = [{"type": "function", "function": {"name": "get_weather",
                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        block = coli_tools.render_tools_system(tools)
        self.assertIn("get_weather", block)
        self.assertIn("<tools>", block)
        self.assertIn("<tool_call>", block)

    def test_empty_tools(self):
        self.assertEqual(coli_tools.render_tools_system([]), "")
        self.assertEqual(coli_tools.render_tools_system(None), "")

    def test_replay_assistant_calls(self):
        calls = [{"id": "call_0", "type": "function", "function": {
            "name": "search", "arguments": json.dumps({"q": "cajun recipes", "limit": 5})}}]
        out = coli_tools.render_assistant_tool_calls(calls)
        self.assertIn("<tool_call>search", out)
        self.assertIn("<arg_key>q</arg_key>", out)
        self.assertIn("<arg_value>cajun recipes</arg_value>", out)
        self.assertIn("<arg_value>5</arg_value>", out)      # non-string coerced via json
        self.assertTrue(out.endswith("</tool_call>"))

    def test_tool_result(self):
        out = coli_tools.render_tool_result('{"temp": 72}')
        self.assertTrue(out.startswith("<|observation|>"))
        self.assertIn("<tool_response>", out)


class ParseCalls(unittest.TestCase):
    def test_no_call(self):
        clean, calls = coli_tools.parse_tool_calls("Just a normal answer.")
        self.assertEqual(clean, "Just a normal answer.")
        self.assertIsNone(calls)

    def test_single_native_call(self):
        text = ("Let me check that.\n<tool_call>get_weather\n"
                "<arg_key>city</arg_key>\n<arg_value>New Orleans</arg_value>\n</tool_call>")
        clean, calls = coli_tools.parse_tool_calls(text)
        self.assertEqual(clean, "Let me check that.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "New Orleans"})

    def test_typed_args(self):
        text = ("<tool_call>set_temp\n<arg_key>value</arg_key>\n<arg_value>72</arg_value>\n"
                "<arg_key>on</arg_key>\n<arg_value>true</arg_value>\n</tool_call>")
        _, calls = coli_tools.parse_tool_calls(text)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args, {"value": 72, "on": True})       # coerced from strings

    def test_parallel_calls(self):
        text = ("<tool_call>a\n<arg_key>x</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"
                "<tool_call>b\n<arg_key>y</arg_key>\n<arg_value>2</arg_value>\n</tool_call>")
        _, calls = coli_tools.parse_tool_calls(text)
        self.assertEqual([c["function"]["name"] for c in calls], ["a", "b"])

    def test_json_body_fallback(self):
        text = '<tool_call>search\n{"q": "test", "n": 3}\n</tool_call>'
        _, calls = coli_tools.parse_tool_calls(text)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"q": "test", "n": 3})

    def test_int4_mangled_opening_tags(self):
        # Real GLM-5.2 int4 output: opening <arg_key>/<arg_value> mangle to the
        # wrong close tag, but the structure survives. Captured on the POWER8.
        text = "<tool_call>get_weather</arg_value>city</arg_key>\nNew Orleans</arg_value></tool_call>"
        clean, calls = coli_tools.parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "New Orleans"})

    def test_int4_multi_arg_mangled(self):
        text = ("<tool_call>write_file</arg_value>path</arg_key>/tmp/x.txt</arg_value>"
                "content</arg_key>hello world</arg_value></tool_call>")
        _, calls = coli_tools.parse_tool_calls(text)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args, {"path": "/tmp/x.txt", "content": "hello world"})

    def test_missing_close_at_eos(self):
        text = "<tool_call>ping\n<arg_key>host</arg_key>\n<arg_value>10.0.0.1</arg_value>\n"
        _, calls = coli_tools.parse_tool_calls(text)
        self.assertEqual(calls[0]["function"]["name"], "ping")

    def test_ids_are_deterministic(self):
        text = "<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"
        _, c1 = coli_tools.parse_tool_calls(text)
        _, c2 = coli_tools.parse_tool_calls(text)
        self.assertEqual(c1[0]["id"], c2[0]["id"])


class RoundTrip(unittest.TestCase):
    def test_render_then_parse(self):
        calls = [{"id": "x", "type": "function", "function": {
            "name": "lookup", "arguments": json.dumps({"key": "value", "count": 10})}}]
        rendered = coli_tools.render_assistant_tool_calls(calls)
        _, parsed = coli_tools.parse_tool_calls(rendered)
        self.assertEqual(parsed[0]["function"]["name"], "lookup")
        self.assertEqual(json.loads(parsed[0]["function"]["arguments"]), {"key": "value", "count": 10})


if __name__ == "__main__":
    unittest.main()
