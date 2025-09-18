# multi_tool_agent/agent.py
"""
Merged agent: safe calculator + improved Wikipedia tool with logging,
requests session with retries, and an in-memory TTL cache.
"""
from __future__ import annotations

import ast
import math
import operator as op
import logging
import time
from collections import OrderedDict
from typing import Any, Dict, Optional
import urllib.parse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from google.adk.agents import Agent

# ---------------- Logging ----------------
logger = logging.getLogger("calc_wiki_agent")
if not logger.handlers:
    # Basic config if not configured by the host app
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# ---------------- Safe calculator ----------------
BINARY_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}

UNARY_OPS = {
    ast.UAdd: lambda x: +x,
    ast.USub: lambda x: -x,
}

ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,       # natural log
    "log10": math.log10,
    "exp": math.exp,
    "pow": math.pow,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
}

ALLOWED_CONSTANTS = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate an AST node using allowed ops/functions."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):  # python3.8+
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants are allowed.")

    if isinstance(node, ast.Num):  # older AST
        return node.n

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op_type = type(node.op)
        if op_type in BINARY_OPS:
            func = BINARY_OPS[op_type]
            return func(left, right)
        raise ValueError(f"Operator {op_type} is not allowed.")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        utype = type(node.op)
        if utype in UNARY_OPS:
            return UNARY_OPS[utype](operand)
        raise ValueError(f"Unary operator {utype} not allowed.")

    if isinstance(node, ast.Call):
        # Only allow direct function calls like sqrt(9) or sin(0.5)
        if isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in ALLOWED_FUNCS:
                raise ValueError(f"Function '{fname}' is not allowed.")
            # only positional args allowed, no keywords
            args = [_eval_node(a) for a in node.args]
            return ALLOWED_FUNCS[fname](*args)
        raise ValueError("Only direct function calls are allowed.")

    if isinstance(node, ast.Name):
        # allow a few safe constants like pi, e
        nid = node.id
        if nid in ALLOWED_CONSTANTS:
            return ALLOWED_CONSTANTS[nid]
        raise ValueError(f"Name '{nid}' is not allowed.")

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> Dict[str, Any]:
    """
    Safely evaluate a math expression and return a dict expected by ADK tools.
    Supported: + - * / // % **, unary +/-, whitelisted functions and constants.
    """
    try:
        if not expression or not expression.strip():
            return {"status": "error", "message": "Empty expression"}

        expr = expression.replace("^", "**")
        node = ast.parse(expr, mode="eval")
        result = _eval_node(node)
        logger.info("Calculated expression=%s result=%s", expression, result)
        return {"status": "success", "result": result, "report": f"{expression} = {result}"}
    except ZeroDivisionError:
        logger.warning("Division by zero in expression=%s", expression)
        return {"status": "error", "message": "Division by zero."}
    except Exception as e:
        logger.exception("Could not evaluate expression: %s", expression)
        return {"status": "error", "message": f"Could not evaluate expression: {e}"}


# ---------------- Requests session with retries ----------------
def _build_session(retries: int = 3, backoff: float = 0.4) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST"]),
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


SESSION = _build_session()


# ---------------- In-memory TTL LRU cache ----------------
class TTLCache:
    """
    Small ordered dict TTL cache with maxsize eviction (LRU-like).
    Stored entries: key -> (value, ts)
    """
    def __init__(self, maxsize: int = 256, ttl_seconds: int = 3600):
        self.maxsize = maxsize
        self.ttl = ttl_seconds
        self.store: "OrderedDict[str, tuple[Dict[str, Any], float]]" = OrderedDict()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        item = self.store.get(key)
        if not item:
            return None
        value, ts = item
        if time.time() - ts > self.ttl:
            # expired
            logger.debug("Cache expired for key=%s", key)
            self.store.pop(key, None)
            return None
        # move to end -> recent
        self.store.move_to_end(key)
        return value

    def set(self, key: str, value: Dict[str, Any]) -> None:
        if key in self.store:
            self.store.move_to_end(key)
        self.store[key] = (value, time.time())
        # evict oldest if needed
        while len(self.store) > self.maxsize:
            popped = self.store.popitem(last=False)
            logger.debug("Evicted cache key=%s", popped[0])


WIKI_CACHE = TTLCache(maxsize=512, ttl_seconds=60 * 60)  # 1 hour TTL


# ---------------- Wikipedia tool ----------------
WIKIPEDIA_API_SEARCH = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"

# Replace contact@example.com with an address you control or remove the email part
USER_AGENT = "CalcWikiAgent/1.0 (contact: contact@example.com)"
HEADERS = {"User-Agent": USER_AGENT}


def wiki_search(query: str) -> Dict[str, Any]:
    """
    Search Wikipedia (action=query/list=search) and return a summary + url.
    Uses SESSION with retries and a TTL cache to reduce repeated calls.
    """
    try:
        if not query or not query.strip():
            return {"status": "error", "message": "Empty query."}

        qkey = query.strip().lower()
        cached = WIKI_CACHE.get(qkey)
        if cached:
            logger.info("Wiki cache hit for query=%s", qkey)
            return cached

        logger.info("Searching Wikipedia for query=%s", query)
        # 1) search
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 1,
            "format": "json",
        }
        r = SESSION.get(WIKIPEDIA_API_SEARCH, params=params, headers=HEADERS, timeout=8)
        if r.status_code != 200:
            logger.warning("Wikipedia search HTTP %s for query=%s", r.status_code, query)
            return {"status": "error", "message": f"Wikipedia search failed (HTTP {r.status_code})."}

        j = r.json()
        hits = j.get("query", {}).get("search", [])
        if not hits:
            logger.info("No wiki hit for query=%s", query)
            return {"status": "error", "message": f"No Wikipedia page found for '{query}'."}

        title = hits[0].get("title")
        if not title:
            return {"status": "error", "message": "Search returned no title."}

        # 2) fetch summary
        url_title = urllib.parse.quote(title, safe="")
        s = SESSION.get(WIKIPEDIA_SUMMARY.format(url_title), headers=HEADERS, timeout=8)
        if s.status_code != 200:
            # fallback to canonical page URL but report error status
            page_url = f"https://en.wikipedia.org/wiki/{url_title}"
            result = {
                "status": "error",
                "message": f"Could not fetch summary for '{title}' (HTTP {s.status_code}).",
                "title": title,
                "url": page_url,
            }
            WIKI_CACHE.set(qkey, result)
            logger.warning("Summary fetch failed for title=%s HTTP=%s", title, s.status_code)
            return result

        jd = s.json()
        summary = jd.get("extract") or ""
        page_url = jd.get("content_urls", {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{url_title}"

        result = {"status": "success", "title": title, "summary": summary, "url": page_url}
        WIKI_CACHE.set(qkey, result)
        logger.info("Wiki success for query=%s -> title=%s", qkey, title)
        return result
    except requests.exceptions.RequestException as re:
        logger.exception("Network error calling Wikipedia for query=%s", query)
        return {"status": "error", "message": f"Network error when calling Wikipedia: {re}"}
    except Exception as e:
        logger.exception("Unexpected error in wiki_search for query=%s", query)
        return {"status": "error", "message": str(e)}


# ---------------- ADK Agent ----------------
root_agent = Agent(
    name="calc_wiki_agent",
    model="gemini-2.0-flash",
    description="Agent that evaluates math expressions safely and fetches Wikipedia summaries (robust).",
    instruction=(
        "Be concise. Use the calculator tool for math expressions and the wiki_search tool for factual lookups. "
        "Prefer tools over inventing facts."
    ),
    tools=[safe_calculate, wiki_search],
)


# ---------------- Local testing ----------------
if __name__ == "__main__":
    # quick calculator tests
    print("calc 2+3*4 ->", safe_calculate("2+3*4"))
    print("calc sqrt(16)+2 ->", safe_calculate("sqrt(16)+2"))
    print("calc pi * 2 ->", safe_calculate("pi * 2"))

    # quick wiki tests (live network)
    print("\nWiki test: Python (programming language)")
    out = wiki_search("Python (programming language)")
    print(out.get("status"))
    print(out.get("title"))
    print(out.get("summary", "")[:300], "...")
    print("url:", out.get("url"))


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
#         "content_urls": {
#             "desktop": {"page": "https://en.wikipedia.org/wiki/Python_(programming_language)"}},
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
#     summary_json = {
#         "extract": "Cached page summary",
#         "content_urls": {"desktop": {"page": "https://.../CachedPage"}}
#     }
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
