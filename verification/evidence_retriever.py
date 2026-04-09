from retrieval.wiki_retriever import retrieve_wikipedia

def retrieve_evidence(claim, main_entity):
    return retrieve_wikipedia(main_entity)