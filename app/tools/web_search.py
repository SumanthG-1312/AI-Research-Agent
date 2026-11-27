
from ddgs import DDGS
import json


def web_search(query: str) -> str:
    """Search the web and return relevant results."""

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.text(
                    query,
                    max_results=5
                )
            )

        formatted_results = []

        for item in results:
            formatted_results.append({
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", "")
            })

        return json.dumps(
            formatted_results,
            ensure_ascii=False
        )

    except Exception as error:
        return json.dumps({
            "error": str(error),
            "results": []
        })
