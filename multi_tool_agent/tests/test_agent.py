# # tests/test_agent.py
# import json
# import time
# from unittest.mock import patch, MagicMock
#
# import pytest
#
# from multi_tool_agent import agent as ag
#
#
# # Helper to build a fake Response-like object
# class FakeResponse:
#     def __init__(self, status_code=200, json_data=None):
#         self.status_code = status_code
#         self._json = json_data or {}
#
#     def json(self):
#         return self._json
#
#
# # ---------------- Tests for safe_calculate ----------------
# @pytest.mark.parametrize(
#     "expr, expected",
#     [
#         ("2+3*4", 14),
#         ("(2+3)*4", 20),
#         ("2^3", 8),  # ^ gets translated to **
#         ("sqrt(16) + 2", 6.0),
#         ("abs(-5) + round(2.4)", 7),
#     ],
# )
# def test_safe_calculate_success(expr, expected):
#     res = ag.safe_calculate(expr)
#     assert res["status"] == "success"
#     # numeric result may be int or float; compare numerically
#     assert pytest.approx(expected) == res["result"]
#
#
# def test_safe_calculate_empty():
#     res = ag.safe_calculate("   ")
#     assert res["status"] == "error"
#     assert "Empty" in res["message"]
#
#
# def test_safe_calculate_division_by_zero():
#     res = ag.safe_calculate("1/0")
#     assert res["status"] == "error"
#     assert "Division by zero" in res["message"]
#
#
# def test_safe_calculate_disallowed_function():
#     res = ag.safe_calculate("__import__('os').system('echo hi')")
#     assert res["status"] == "error"
#     assert "Could not evaluate" in res["message"]
#
#
# # ---------------- Tests for wiki_search (mocking requests.get) ----------------
# def test_wiki_search_success(monkeypatch):
#     # Prepare the fake responses for two calls:
#     # 1) action=query search -> returns a title
#     # 2) summary endpoint -> returns extract + content_urls
#     search_json = {"query": {"search": [{"title": "Python (programming language)"}]}}
#     summary_json = {
#         "extract": "Python is a programming language that lets you work quickly.",
#         "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Python_(programming_language)"}},
#     }
#
#     responses = [
#         FakeResponse(200, search_json),
#         FakeResponse(200, summary_json),
#     ]
#
#     mock_get = MagicMock(side_effect=responses)
#
#     monkeypatch.setattr("requests.get", mock_get)
#
#     # Clear cache before test
#     ag._wiki_cache.clear()
#
#     out = ag.wiki_search("Python programming")
#     assert out["status"] == "success"
#     assert "Python (programming language)" in out["title"]
#     assert "Python is a programming language" in out["summary"]
#     assert out["url"].startswith("https://")
#
#     # Ensure requests.get was called twice (search + summary)
#     assert mock_get.call_count == 2
#
#
# def test_wiki_search_no_results(monkeypatch):
#     search_json = {"query": {"search": []}}
#     mock_get = MagicMock(return_value=FakeResponse(200, search_json))
#     monkeypatch.setattr("requests.get", mock_get)
#
#     ag._wiki_cache.clear()
#     out = ag.wiki_search("asdkfjlasdf-not-found")
#     assert out["status"] == "error"
#     assert "No Wikipedia page found" in out["message"]
#     assert mock_get.call_count == 1
#
#
# def test_wiki_search_summary_fail(monkeypatch):
#     # search ok, summary endpoint fails
#     search_json = {"query": {"search": [{"title": "SomePage"}]}}
#     responses = [
#         FakeResponse(200, search_json),
#         FakeResponse(500, {"detail": "server error"}),
#     ]
#     mock_get = MagicMock(side_effect=responses)
#     monkeypatch.setattr("requests.get", mock_get)
#
#     ag._wiki_cache.clear()
#     out = ag.wiki_search("SomePage")
#     # function returns an error dict but includes title/url fallback
#     assert out["status"] == "error"
#     assert "Could not fetch summary" in out["message"]
#     assert "title" in out and out["title"] == "SomePage"
#     assert "url" in out
#     assert mock_get.call_count == 2
#
#
# def test_wiki_search_cache(monkeypatch):
#     # Ensure cache prevents repeated network calls
#     search_json = {"query": {"search": [{"title": "CachedPage"}]}}
#     summary_json = {"extract": "Cached page summary", "content_urls": {"desktop": {"page": "https://.../CachedPage"}}}
#     responses = [
#         FakeResponse(200, search_json),
#         FakeResponse(200, summary_json),
#     ]
#     mock_get = MagicMock(side_effect=responses)
#     monkeypatch.setattr("requests.get", mock_get)
#
#     ag._wiki_cache.clear()
#
#     out1 = ag.wiki_search("CachedPage")
#     assert out1["status"] == "success"
#     # second call should hit cache and not call requests.get again
#     out2 = ag.wiki_search("CachedPage")
#     assert out2["status"] == "success"
#     assert mock_get.call_count == 2  # still only search+summary once
#
#
# # ---------------- Optional: small integration style test for calculator + wiki interplay ----------------
# def test_agent_tools_exist():
#     # sanity check: ADK agent has both tools registered
#     assert hasattr(ag, "root_agent")
#     assert isinstance(ag.root_agent.tools, list)
#     names = [t.__name__ for t in ag.root_agent.tools]
#     assert "safe_calculate" in names
#     assert "wiki_search" in names
