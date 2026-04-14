import wikipedia
from config import WIKI_CHAR_LIMIT

def retrieve_wikipedia(query):
    try:
        results = wikipedia.search(query)
        print("[Search Results]:", results[:3])

        if not results:
            return ""

        # prioritize best match
        for title in results:
            if query.lower() in title.lower():
                page = wikipedia.page(title)
                return page.content[:WIKI_CHAR_LIMIT]

        page = wikipedia.page(results[0])
        return page.content[:WIKI_CHAR_LIMIT]

    except Exception as e:
        print("[Retrieval Error]", e)
        return ""