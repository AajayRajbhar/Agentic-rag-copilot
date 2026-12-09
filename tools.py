import ast
import math
import operator
from typing import Any

from duckduckgo_search import DDGS
from langchain_core.tools import tool
import yfinance as yf

from ingest import get_vector_store

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unsupported identifier: {node.id}")

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large (max magnitude 1000).")
        return _BIN_OPS[type(node.op)](left, right)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _SAFE_FUNCS or node.keywords:
            raise ValueError(f"Unsupported function call: {func_name}")
        args = [_eval_ast_node(arg) for arg in node.args]
        return _SAFE_FUNCS[func_name](*args)

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@tool
def search_documents(query: str) -> str:
    """Search the ingested PDF knowledge base in PGVector and return top matching chunks with [source, page] citations."""
    try:
        vector_store = get_vector_store()
        docs = vector_store.similarity_search(query, k=4)
        if not docs:
            return "No relevant documents found in the knowledge base."

        formatted_chunks = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            formatted_chunks.append(f"[{source}, page {page}]\n{doc.page_content}")

        return "\n\n---\n\n".join(formatted_chunks)
    except Exception as e:
        return f"Error searching documents: {e}"


@tool
def web_search(query: str) -> str:
    """Search the live web using DuckDuckGo and return the top 3 results."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))

        if not results:
            return "No web search results found."

        formatted_results = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No title")
            href = item.get("href", "")
            body = item.get("body", "")
            formatted_results.append(f"{idx}. {title}\nURL: {href}\nSnippet: {body}")

        return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Error performing web search: {e}"


@tool
def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression (supports +, -, *, /, //, %, **, sqrt, log, trig, pi, e)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast_node(tree)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression '{expression}': {e}"


@tool
def get_stock_price(ticker: str) -> str:
    """Fetch the current price and previous close for a stock ticker using yfinance."""
    try:
        symbol = ticker.strip().upper()
        if not symbol:
            return "Error: ticker symbol cannot be empty."

        stock = yf.Ticker(symbol)
        fast_info: Any = getattr(stock, "fast_info", None)

        current_price = None
        prev_close = None
        currency = ""

        if fast_info is not None:
            current_price = fast_info.get("lastPrice") or fast_info.get("last_price")
            prev_close = fast_info.get("previousClose") or fast_info.get("previous_close")
            currency = fast_info.get("currency") or ""

        if current_price is None or prev_close is None:
            hist = stock.history(period="5d")
            if hist.empty:
                return f"No price data found for ticker '{symbol}'."
            current_price = float(hist["Close"].iloc[-1])
            prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else current_price

        change = current_price - prev_close
        pct_change = (change / prev_close * 100) if prev_close else 0.0
        currency_prefix = f"{currency} " if currency else ""

        return (
            f"{symbol}: Current Price = {currency_prefix}{current_price:.2f}, "
            f"Previous Close = {currency_prefix}{prev_close:.2f}, "
            f"Change = {change:+.2f} ({pct_change:+.2f}%)"
        )
    except Exception as e:
        return f"Error fetching stock price for '{ticker}': {e}"


TOOLS = [search_documents, web_search, calculate, get_stock_price]