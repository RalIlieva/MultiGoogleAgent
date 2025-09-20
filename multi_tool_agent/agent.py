# multi_tool_agent/agent.py
"""
Merged agent: safe calculator + improved Wikipedia tool with logging,
requests session with retries, and an in-memory TTL cache.
Compatibility shim `_wiki_cache` added for tests.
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

    def clear(self) -> None:
        self.store.clear()


WIKI_CACHE = TTLCache(maxsize=512, ttl_seconds=60 * 60)  # 1 hour TTL

# ---------------- Compatibility shim for tests ----------------
class _CompatCache:
    """Provide a minimal .clear() API expected by older tests."""
    def clear(self) -> None:
        WIKI_CACHE.clear()

# module-level variable named `_wiki_cache` kept for test compatibility
_wiki_cache = _CompatCache()


# ---------------- Wikipedia tool ----------------
WIKIPEDIA_API_SEARCH = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"

# Replace contact@example.com with an address you control or remove the email part
USER_AGENT = "CalcWikiAgent/1.0 (contact: contact@example.com)"
HEADERS = {"User-Agent": USER_AGENT}


def wiki_search(query: str) -> Dict[str, Any]:
    """
    Search Wikipedia (action=query/list=search) and return a summary + url.
    Uses requests.get (so tests can monkeypatch requests.get) and a TTL cache.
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
        # use requests.get so tests that patch requests.get work
        r = requests.get(WIKIPEDIA_API_SEARCH, params=params, headers=HEADERS, timeout=8)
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

        # 2) fetch summary (requests.get so tests can patch)
        url_title = urllib.parse.quote(title, safe="")
        s = requests.get(WIKIPEDIA_SUMMARY.format(url_title), headers=HEADERS, timeout=8)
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



## #Second version
# # multi_tool_agent/agent.py
# """
# Merged agent: safe calculator + improved Wikipedia tool with logging,
# requests session with retries, and an in-memory TTL cache.
# """
# from __future__ import annotations
#
# import ast
# import math
# import operator as op
# import logging
# import time
# from collections import OrderedDict
# from typing import Any, Dict, Optional
# import urllib.parse
#
# import requests
# from requests.adapters import HTTPAdapter
# from urllib3.util.retry import Retry
#
# from google.adk.agents import Agent
#
# # ---------------- Logging ----------------
# logger = logging.getLogger("calc_wiki_agent")
# if not logger.handlers:
#     # Basic config if not configured by the host app
#     handler = logging.StreamHandler()
#     formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s")
#     handler.setFormatter(formatter)
#     logger.addHandler(handler)
# logger.setLevel(logging.INFO)
#
#
# # ---------------- Safe calculator ----------------
# BINARY_OPS = {
#     ast.Add: op.add,
#     ast.Sub: op.sub,
#     ast.Mult: op.mul,
#     ast.Div: op.truediv,
#     ast.FloorDiv: op.floordiv,
#     ast.Mod: op.mod,
#     ast.Pow: op.pow,
# }
#
# UNARY_OPS = {
#     ast.UAdd: lambda x: +x,
#     ast.USub: lambda x: -x,
# }
#
# ALLOWED_FUNCS = {
#     "sqrt": math.sqrt,
#     "sin": math.sin,
#     "cos": math.cos,
#     "tan": math.tan,
#     "log": math.log,       # natural log
#     "log10": math.log10,
#     "exp": math.exp,
#     "pow": math.pow,
#     "abs": abs,
#     "round": round,
#     "floor": math.floor,
#     "ceil": math.ceil,
# }
#
# ALLOWED_CONSTANTS = {"pi": math.pi, "e": math.e}
#
#
# def _eval_node(node: ast.AST) -> float:
#     """Recursively evaluate an AST node using allowed ops/functions."""
#     if isinstance(node, ast.Expression):
#         return _eval_node(node.body)
#
#     if isinstance(node, ast.Constant):  # python3.8+
#         if isinstance(node.value, (int, float)):
#             return node.value
#         raise ValueError("Only numeric constants are allowed.")
#
#     if isinstance(node, ast.Num):  # older AST
#         return node.n
#
#     if isinstance(node, ast.BinOp):
#         left = _eval_node(node.left)
#         right = _eval_node(node.right)
#         op_type = type(node.op)
#         if op_type in BINARY_OPS:
#             func = BINARY_OPS[op_type]
#             return func(left, right)
#         raise ValueError(f"Operator {op_type} is not allowed.")
#
#     if isinstance(node, ast.UnaryOp):
#         operand = _eval_node(node.operand)
#         utype = type(node.op)
#         if utype in UNARY_OPS:
#             return UNARY_OPS[utype](operand)
#         raise ValueError(f"Unary operator {utype} not allowed.")
#
#     if isinstance(node, ast.Call):
#         # Only allow direct function calls like sqrt(9) or sin(0.5)
#         if isinstance(node.func, ast.Name):
#             fname = node.func.id
#             if fname not in ALLOWED_FUNCS:
#                 raise ValueError(f"Function '{fname}' is not allowed.")
#             # only positional args allowed, no keywords
#             args = [_eval_node(a) for a in node.args]
#             return ALLOWED_FUNCS[fname](*args)
#         raise ValueError("Only direct function calls are allowed.")
#
#     if isinstance(node, ast.Name):
#         # allow a few safe constants like pi, e
#         nid = node.id
#         if nid in ALLOWED_CONSTANTS:
#             return ALLOWED_CONSTANTS[nid]
#         raise ValueError(f"Name '{nid}' is not allowed.")
#
#     raise ValueError(f"Unsupported expression element: {type(node).__name__}")
#
#
# def safe_calculate(expression: str) -> Dict[str, Any]:
#     """
#     Safely evaluate a math expression and return a dict expected by ADK tools.
#     Supported: + - * / // % **, unary +/-, whitelisted functions and constants.
#     """
#     try:
#         if not expression or not expression.strip():
#             return {"status": "error", "message": "Empty expression"}
#
#         expr = expression.replace("^", "**")
#         node = ast.parse(expr, mode="eval")
#         result = _eval_node(node)
#         logger.info("Calculated expression=%s result=%s", expression, result)
#         return {"status": "success", "result": result, "report": f"{expression} = {result}"}
#     except ZeroDivisionError:
#         logger.warning("Division by zero in expression=%s", expression)
#         return {"status": "error", "message": "Division by zero."}
#     except Exception as e:
#         logger.exception("Could not evaluate expression: %s", expression)
#         return {"status": "error", "message": f"Could not evaluate expression: {e}"}
#
#
# # ---------------- Requests session with retries ----------------
# def _build_session(retries: int = 3, backoff: float = 0.4) -> requests.Session:
#     s = requests.Session()
#     retry = Retry(
#         total=retries,
#         read=retries,
#         connect=retries,
#         backoff_factor=backoff,
#         status_forcelist=(429, 500, 502, 503, 504),
#         allowed_methods=frozenset(["GET", "POST"]),
#     )
#     adapter = HTTPAdapter(max_retries=retry)
#     s.mount("https://", adapter)
#     s.mount("http://", adapter)
#     return s
#
#
# SESSION = _build_session()
#
#
# # ---------------- In-memory TTL LRU cache ----------------
# class TTLCache:
#     """
#     Small ordered dict TTL cache with maxsize eviction (LRU-like).
#     Stored entries: key -> (value, ts)
#     """
#     def __init__(self, maxsize: int = 256, ttl_seconds: int = 3600):
#         self.maxsize = maxsize
#         self.ttl = ttl_seconds
#         self.store: "OrderedDict[str, tuple[Dict[str, Any], float]]" = OrderedDict()
#
#     def get(self, key: str) -> Optional[Dict[str, Any]]:
#         item = self.store.get(key)
#         if not item:
#             return None
#         value, ts = item
#         if time.time() - ts > self.ttl:
#             # expired
#             logger.debug("Cache expired for key=%s", key)
#             self.store.pop(key, None)
#             return None
#         # move to end -> recent
#         self.store.move_to_end(key)
#         return value
#
#     def set(self, key: str, value: Dict[str, Any]) -> None:
#         if key in self.store:
#             self.store.move_to_end(key)
#         self.store[key] = (value, time.time())
#         # evict oldest if needed
#         while len(self.store) > self.maxsize:
#             popped = self.store.popitem(last=False)
#             logger.debug("Evicted cache key=%s", popped[0])
#
#
# WIKI_CACHE = TTLCache(maxsize=512, ttl_seconds=60 * 60)  # 1 hour TTL
#
#
# # ---------------- Wikipedia tool ----------------
# WIKIPEDIA_API_SEARCH = "https://en.wikipedia.org/w/api.php"
# WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"
#
# # Replace contact@example.com with an address you control or remove the email part
# USER_AGENT = "CalcWikiAgent/1.0 (contact: contact@example.com)"
# HEADERS = {"User-Agent": USER_AGENT}
#
#
# def wiki_search(query: str) -> Dict[str, Any]:
#     """
#     Search Wikipedia (action=query/list=search) and return a summary + url.
#     Uses SESSION with retries and a TTL cache to reduce repeated calls.
#     """
#     try:
#         if not query or not query.strip():
#             return {"status": "error", "message": "Empty query."}
#
#         qkey = query.strip().lower()
#         cached = WIKI_CACHE.get(qkey)
#         if cached:
#             logger.info("Wiki cache hit for query=%s", qkey)
#             return cached
#
#         logger.info("Searching Wikipedia for query=%s", query)
#         # 1) search
#         params = {
#             "action": "query",
#             "list": "search",
#             "srsearch": query,
#             "srlimit": 1,
#             "format": "json",
#         }
#         r = SESSION.get(WIKIPEDIA_API_SEARCH, params=params, headers=HEADERS, timeout=8)
#         if r.status_code != 200:
#             logger.warning("Wikipedia search HTTP %s for query=%s", r.status_code, query)
#             return {"status": "error", "message": f"Wikipedia search failed (HTTP {r.status_code})."}
#
#         j = r.json()
#         hits = j.get("query", {}).get("search", [])
#         if not hits:
#             logger.info("No wiki hit for query=%s", query)
#             return {"status": "error", "message": f"No Wikipedia page found for '{query}'."}
#
#         title = hits[0].get("title")
#         if not title:
#             return {"status": "error", "message": "Search returned no title."}
#
#         # 2) fetch summary
#         url_title = urllib.parse.quote(title, safe="")
#         s = SESSION.get(WIKIPEDIA_SUMMARY.format(url_title), headers=HEADERS, timeout=8)
#         if s.status_code != 200:
#             # fallback to canonical page URL but report error status
#             page_url = f"https://en.wikipedia.org/wiki/{url_title}"
#             result = {
#                 "status": "error",
#                 "message": f"Could not fetch summary for '{title}' (HTTP {s.status_code}).",
#                 "title": title,
#                 "url": page_url,
#             }
#             WIKI_CACHE.set(qkey, result)
#             logger.warning("Summary fetch failed for title=%s HTTP=%s", title, s.status_code)
#             return result
#
#         jd = s.json()
#         summary = jd.get("extract") or ""
#         page_url = jd.get("content_urls", {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{url_title}"
#
#         result = {"status": "success", "title": title, "summary": summary, "url": page_url}
#         WIKI_CACHE.set(qkey, result)
#         logger.info("Wiki success for query=%s -> title=%s", qkey, title)
#         return result
#     except requests.exceptions.RequestException as re:
#         logger.exception("Network error calling Wikipedia for query=%s", query)
#         return {"status": "error", "message": f"Network error when calling Wikipedia: {re}"}
#     except Exception as e:
#         logger.exception("Unexpected error in wiki_search for query=%s", query)
#         return {"status": "error", "message": str(e)}
#
#
# # ---------------- ADK Agent ----------------
# root_agent = Agent(
#     name="calc_wiki_agent",
#     model="gemini-2.0-flash",
#     description="Agent that evaluates math expressions safely and fetches Wikipedia summaries (robust).",
#     instruction=(
#         "Be concise. Use the calculator tool for math expressions and the wiki_search tool for factual lookups. "
#         "Prefer tools over inventing facts."
#     ),
#     tools=[safe_calculate, wiki_search],
# )
#
#
# # ---------------- Local testing ----------------
# if __name__ == "__main__":
#     # quick calculator tests
#     print("calc 2+3*4 ->", safe_calculate("2+3*4"))
#     print("calc sqrt(16)+2 ->", safe_calculate("sqrt(16)+2"))
#     print("calc pi * 2 ->", safe_calculate("pi * 2"))
#
#     # quick wiki tests (live network)
#     print("\nWiki test: Python (programming language)")
#     out = wiki_search("Python (programming language)")
#     print(out.get("status"))
#     print(out.get("title"))
#     print(out.get("summary", "")[:300], "...")
#     print("url:", out.get("url"))

## Initial version
# # multi_tool_agent/agent.py
# import ast
# import math
# import operator as op
# import requests
# import urllib.parse
# import time
# from google.adk.agents import Agent
# from typing import Any, Dict
#
#
# # ---------------- Safe calculator ----------------
# BINARY_OPS = {
#     ast.Add: op.add,
#     ast.Sub: op.sub,
#     ast.Mult: op.mul,
#     ast.Div: op.truediv,
#     ast.FloorDiv: op.floordiv,
#     ast.Mod: op.mod,
#     ast.Pow: op.pow,
# }
#
# UNARY_OPS = {
#     ast.UAdd: lambda x: +x,
#     ast.USub: lambda x: -x,
# }
#
# ALLOWED_FUNCS = {
#     "sqrt": math.sqrt,
#     "sin": math.sin,
#     "cos": math.cos,
#     "tan": math.tan,
#     "log": math.log,
#     "log10": math.log10,
#     "exp": math.exp,
#     "pow": math.pow,
#     "abs": abs,
#     "round": round,
#     "floor": math.floor,
#     "ceil": math.ceil,
# }
#
#
# def _eval_node(node: ast.AST) -> float:
#     """
#     Recursively evaluate an AST node using allowed ops/functions.
#     """
#     # Expression root
#     if isinstance(node, ast.Expression):
#         return _eval_node(node.body)
#
#     # Numeric constant (py3.8+)
#     if isinstance(node, ast.Constant):
#         if isinstance(node.value, (int, float)):
#             return node.value
#         raise ValueError("Only numeric constants are allowed.")
#
#     # Older AST node for numbers
#     if isinstance(node, ast.Num):
#         return node.n
#
#     # Binary operations
#     if isinstance(node, ast.BinOp):
#         left = _eval_node(node.left)
#         right = _eval_node(node.right)
#         op_type = type(node.op)
#         if op_type in BINARY_OPS:
#             func = BINARY_OPS[op_type]
#             return func(left, right)
#         raise ValueError(f"Operator {op_type} is not allowed.")
#
#     # Unary operations (+/-)
#     if isinstance(node, ast.UnaryOp):
#         operand = _eval_node(node.operand)
#         utype = type(node.op)
#         if utype in UNARY_OPS:
#             return UNARY_OPS[utype](operand)
#         raise ValueError(f"Unary operator {utype} not allowed.")
#
#     # Function calls (whitelisted only)
#     if isinstance(node, ast.Call):
#         if isinstance(node.func, ast.Name):
#             fname = node.func.id
#             if fname not in ALLOWED_FUNCS:
#                 raise ValueError(f"Function '{fname}' is not allowed.")
#             args = [_eval_node(a) for a in node.args]
#             return ALLOWED_FUNCS[fname](*args)
#         raise ValueError("Only direct function calls are allowed.")
#
#     # Disallow everything else
#     raise ValueError(f"Unsupported expression element: {type(node).__name__}")
#
#
# def safe_calculate(expression: str) -> Dict[str, Any]:
#     """
#     Safely evaluate a math expression and return dict used by ADK tools.
#     Supports + - * / // % **, unary +/-, and whitelisted functions.
#     """
#     try:
#         if not expression or not expression.strip():
#             return {"status": "error", "message": "Empty expression"}
#
#         expr = expression.replace("^", "**")  # allow ^ from users as exponent
#
#         node = ast.parse(expr, mode="eval")
#         result = _eval_node(node)
#         return {"status": "success", "result": result, "report": f"{expression} = {result}"}
#     except ZeroDivisionError:
#         return {"status": "error", "message": "Division by zero."}
#     except Exception as e:
#         return {"status": "error", "message": f"Could not evaluate expression: {e}"}
#
#
# # ---------------- Improved Wikipedia search tool ----------------
# WIKIPEDIA_API_SEARCH = "https://en.wikipedia.org/w/api.php"
# WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"
#
# # IMPORTANT: replace contact@example.com with your email or remove the email part
# USER_AGENT = "CalcWikiAgent/1.0 (contact: contact@example.com)"
# HEADERS = {"User-Agent": USER_AGENT}
#
# # Simple in-memory cache to reduce repeated requests during a session
# _wiki_cache: Dict[str, Dict[str, Any]] = {}
# CACHE_TTL_SECONDS = 60 * 60  # 1 hour
#
#
# def _cache_get(key: str) -> Dict[str, Any] | None:
#     entry = _wiki_cache.get(key)
#     if not entry:
#         return None
#     if time.time() - entry["_ts"] > CACHE_TTL_SECONDS:
#         _wiki_cache.pop(key, None)
#         return None
#     return entry["value"]
#
#
# def _cache_set(key: str, value: Dict[str, Any]) -> None:
#     _wiki_cache[key] = {"value": value, "_ts": time.time()}
#
#
# def wiki_search(query: str) -> Dict[str, Any]:
#     """
#     Search Wikipedia for the best match and return a short summary + page URL.
#     Returns dict with status, title, summary, url on success; error message otherwise.
#     """
#     try:
#         if not query or not query.strip():
#             return {"status": "error", "message": "Empty query."}
#
#         qkey = query.strip().lower()
#         cached = _cache_get(qkey)
#         if cached:
#             return cached
#
#         # 1) Use action=query&list=search (robust)
#         params = {
#             "action": "query",
#             "list": "search",
#             "srsearch": query,
#             "srlimit": 1,
#             "format": "json",
#         }
#         r = requests.get(
#             WIKIPEDIA_API_SEARCH,
#             params=params,
#             headers=HEADERS,
#             timeout=8
#         )
#         if r.status_code != 200:
#             return {
#                 "status": "error",
#                 "message": f"Wikipedia search failed (HTTP {r.status_code})."
#             }
#
#         j = r.json()
#         hits = j.get("query", {}).get("search", [])
#         if not hits:
#             return {
#                 "status": "error",
#                 "message": f"No Wikipedia page found for '{query}'."
#             }
#
#         title = hits[0].get("title")
#         if not title:
#             return {
#                 "status": "error",
#                 "message": "Search returned no title."
#             }
#
#         # 2) Fetch summary via the REST summary endpoint
#         url_title = urllib.parse.quote(title, safe="")
#         s = requests.get(WIKIPEDIA_SUMMARY.format(url_title), headers=HEADERS, timeout=8)
#         if s.status_code != 200:
#             # Return canonical URL even if summary fails
#             page_url = f"https://en.wikipedia.org/wiki/{url_title}"
#             result = {
#                 "status": "error",
#                 "message": f"Could not fetch summary for '{title}' (HTTP {s.status_code}).",
#                 "title": title,
#                 "url": page_url,
#             }
#             _cache_set(qkey, result)
#             return result
#
#         jd = s.json()
#         summary = jd.get("extract") or ""
#         page_url = jd.get(
#             "content_urls", {}
#         ).get(
#             "desktop", {}
#         ).get(
#             "page"
#         ) or f"https://en.wikipedia.org/wiki/{url_title}"
#
#         result = {"status": "success", "title": title, "summary": summary, "url": page_url}
#         _cache_set(qkey, result)
#         return result
#
#     except requests.exceptions.RequestException as re:
#         return {"status": "error", "message": f"Network error when calling Wikipedia: {re}"}
#     except Exception as e:
#         return {"status": "error", "message": str(e)}
#
#
# # ---------------- ADK Agent ----------------
# root_agent = Agent(
#     name="calc_wiki_agent",
#     model="gemini-2.0-flash",
#     description="Agent that evaluates math expressions safely and fetches Wikipedia summaries.",
#     instruction=(
#         "Be concise. Use the calculator tool for math expressions and the wiki_search tool for factual lookups. "
#         "Prefer tools over inventing facts."
#     ),
#     tools=[safe_calculate, wiki_search],
# )
#
#
# # ---------------- Local testing ----------------
# if __name__ == "__main__":
#     print("Local test: safe_calculate('2+3*4') ->", safe_calculate("2+3*4"))
#     print("Local test: safe_calculate('sqrt(16) + 2') ->", safe_calculate("sqrt(16)+2"))
#     print("\nLocal test: wiki_search('Python (programming language)') ->")
#     out = wiki_search("Python (programming language)")
#     print("TITLE:", out.get("title"))
#     print("SUMMARY (first 400 chars):", out.get("summary", "")[:400], "...")
#     print("URL:", out.get("url"))
