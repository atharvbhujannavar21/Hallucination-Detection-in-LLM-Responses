from retrieval.wiki_retriever import retrieve_wikipedia


def retrieve_evidence(claim, main_entity):
    # 🔥 CRITICAL FIX
    # Always use main entity (NOT claim)
    return retrieve_wikipedia(main_entity)