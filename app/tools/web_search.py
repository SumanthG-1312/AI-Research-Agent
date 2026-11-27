
import json
from urllib.parse import urlsplit, urlunsplit

from ddgs import DDGS


def _normalize_url(url: str) -> str:
    """Create a comparison-friendly URL without changing its destination."""
    try:
        parts = urlsplit(url.strip())
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return ""

        return urlunsplit((
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            parts.query,
            "",  # Ignore URL fragments when checking for duplicates.
        ))
    except ValueError:
        return ""


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web and return clean, deduplicated results as JSON."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        formatted_results = []
        seen_urls = set()

        for item in results:
            if not isinstance(item, dict):
                continue

            url = str(item.get("href") or "").strip()
            normalized_url = _normalize_url(url)

            if not normalized_url or normalized_url in seen_urls:
                continue

            seen_urls.add(normalized_url)

            formatted_results.append({
                "title": str(item.get("title") or "Untitled").strip(),
                "url": url,
                "snippet": str(item.get("body") or "").strip(),
            })

            if len(formatted_results) >= max_results:
                break

        return json.dumps(formatted_results, ensure_ascii=False)

    except Exception as error:
        return json.dumps({
            "error": str(error),
            "results": [],
        }, ensure_ascii=False)
