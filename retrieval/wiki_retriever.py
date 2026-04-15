import wikipedia
from wikipedia.exceptions import DisambiguationError, PageError

from config import WIKI_CHAR_LIMIT, WIKI_SEARCH_RESULTS


def _fetch_page_content(title):
    page = wikipedia.page(title, auto_suggest=False)
    return {
        "title": page.title,
        "content": page.content[:WIKI_CHAR_LIMIT],
    }


def retrieve_wikipedia(query):
    try:
        results = wikipedia.search(query, results=WIKI_SEARCH_RESULTS)
        print("[Search Results]:", results[:3])

        if not results:
            return {
                "query": query,
                "results": [],
                "title": "",
                "content": "",
            }

        for title in results:
            try:
                if query.lower() in title.lower():
                    page_data = _fetch_page_content(title)
                    return {"query": query, "results": results[:3], **page_data}
            except (DisambiguationError, PageError):
                continue

        for title in results:
            try:
                page_data = _fetch_page_content(title)
                return {"query": query, "results": results[:3], **page_data}
            except DisambiguationError as exc:
                for option in exc.options[:3]:
                    try:
                        page_data = _fetch_page_content(option)
                        return {"query": query, "results": results[:3], **page_data}
                    except (DisambiguationError, PageError):
                        continue
            except PageError:
                continue

    except Exception as exc:
        print("[Retrieval Error]", exc)

    return {
        "query": query,
        "results": [],
        "title": "",
        "content": "",
    }
