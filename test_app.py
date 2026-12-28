"""Offline smoke tests: no API key or external HTTP calls required."""
import unittest
import json
import httpx
from types import SimpleNamespace
from unittest.mock import patch
import app

ROWS = [{"title": "Example source", "href": "https://example.org", "body": "Example evidence"}]


class ResearchTests(unittest.TestCase):
    @patch.object(app, "DDGS", **{"return_value.text.return_value": ROWS})
    def test_search_deduplicates_and_caps(self, fake):
        s = app.SearchSession(2)
        s.search("one")
        s.search("two")
        s.search("three")
        self.assertEqual(len(s.sources), 1)
        self.assertEqual(fake.return_value.text.call_count, 2)

    @patch.object(app, "DDGS", **{"return_value.text.return_value": ROWS})
    @patch.object(app, "run_agent", side_effect=[RuntimeError("429 rate_limit_exceeded"), "Report [1]"])
    @patch.object(app.time, "sleep")
    def test_fallback(self, _, mock_agent, mock_search):
        result = app.generate_report("Test topic", "General reader", "English", "Standard report",
                                     "fake", app.PRIMARY_MODEL, app.FALLBACK_MODEL, True)
        self.assertTrue(result["fallback"])
        self.assertEqual(result["model"], app.FALLBACK_MODEL)
        self.assertEqual(mock_agent.call_count, 2)
        self.assertFalse(result["citation_warning"])
        self.assertIn("https://example.org", app.export_report(result))

    @patch.object(app, "DDGS", **{"return_value.text.return_value": ROWS})
    @patch.object(app, "run_agent", side_effect=RuntimeError("429 insufficient_quota"))
    def test_quota_does_not_retry(self, mock_agent, _):
        with self.assertRaises(app.ResearchError):
            app.generate_report("Test topic", "General reader", "English", "Standard report",
                                "fake", app.PRIMARY_MODEL, app.FALLBACK_MODEL, True)
        self.assertEqual(mock_agent.call_count, 1)

    def test_actual_crew_construction(self):
        s = app.SearchSession(3)
        with patch.object(app.Crew, "kickoff", return_value=SimpleNamespace(raw="Summary")):
            report = app.run_agent("Test topic", "General reader", "English", "Standard report",
                                   "gsk_test_not_real", app.FALLBACK_MODEL, s)
        self.assertEqual(report, "Summary")

    def test_groq_http_tool_roundtrip(self):
        """Actual Crew kickoff and SDK serialization; only HTTP is mocked."""
        s = app.SearchSession(3)
        s.sources = [{"id": 1, "title": "Seed", "url": "https://example.org",
                      "snippet": "Seed evidence"}]
        calls = []
        def send(client, request, *args, **kwargs):
            self.assertEqual(request.url.host, "api.groq.com")
            self.assertEqual(request.url.path, "/openai/v1/chat/completions")
            data = json.loads(request.content)
            calls.append(data)
            self.assertEqual(data["model"], app.PRIMARY_MODEL)
            self.assertFalse(any("name" in m for m in data["messages"]))
            self.assertEqual(data["reasoning_effort"], "low")
            if len(calls) == 1:
                name = data["tools"][0]["function"]["name"]
                message = {"role": "assistant", "content": None,
                           "tool_calls": [{"id": "call_1", "type": "function",
                                           "function": {"name": name,
                                                        "arguments": '{"query":"evidence"}'}}]}
                finish = "tool_calls"
            else:
                message = {"role": "assistant", "content": "## Report\nFinding [1]."}
                finish = "stop"
            return httpx.Response(200, request=request, json={
                "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
                "model": data["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            })
        with patch.object(httpx.Client, "send", send), patch.object(
                 app, "DDGS", **{"return_value.text.return_value": [
                     {"title": "New", "href": "https://example.com", "body": "More evidence"}]}):
            report = app.run_agent("Test topic", "General reader", "English", "Standard report",
                                   "gsk_test_not_real", app.PRIMARY_MODEL, s)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(s.sources), 2)
        self.assertIn("Finding [1]", report)

    def test_ui_startup(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file("app.py", default_timeout=45).run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.title[0].value, "Research Desk")


if __name__ == "__main__":
    unittest.main()
