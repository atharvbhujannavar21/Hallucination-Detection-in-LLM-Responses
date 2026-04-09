import wikipedia

def retrieve_wikipedia(query):
    try:
        results = wikipedia.search(query)

        print("[Search Results]:", results[:3])

        if not results:
            return ""

        page = wikipedia.page(results[0])
        return page.content[:2000]

    except Exception as e:
        print("[Retrieval Error]", e)
        return ""