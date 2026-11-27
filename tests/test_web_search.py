
import json

import app.tools.web_search as search_module


class FakeDDGS:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def text(self, query, max_results):
        return [
            {
                "title": "First result",
                "href": "https://example.com/article",
                "body": "First snippet",
            },
            {
                "title": "Duplicate result",
                "href": "https://EXAMPLE.com/article#section",
                "body": "Duplicate snippet",
            },
            {
                "title": "Second result",
                "href": "https://another.com/page",
                "body": "Second snippet",
            },
            {
                "title": "Invalid result",
                "href": "not-a-valid-url",
                "body": "Should be ignored",
            },
        ]


def test_web_search_deduplicates_and_filters(monkeypatch):
    monkeypatch.setattr(search_module, "DDGS", FakeDDGS)

    response = search_module.web_search("test query")
    results = json.loads(response)

    assert len(results) == 2
    assert results[0]["title"] == "First result"
    assert results[1]["title"] == "Second result"


def test_web_search_returns_error_structure(monkeypatch):
    class BrokenDDGS(FakeDDGS):
        def text(self, query, max_results):
            raise RuntimeError("Search unavailable")

    monkeypatch.setattr(search_module, "DDGS", BrokenDDGS)

    response = search_module.web_search("test query")
    data = json.loads(response)

    assert "error" in data
    assert data["results"] == []
