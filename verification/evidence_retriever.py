import re

import nltk

from config import (
    ENTITY_MATCH_BONUS,
    ENTITY_MISSING_PENALTY,
    EVIDENCE_MIN_OVERLAP,
    EVIDENCE_WINDOW_SENTENCES,
)
from retrieval.wiki_retriever import retrieve_wikipedia


def _tokenize(text):
    return {
        token
        for token in re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        if token not in {
            "this", "that", "with", "from", "were", "their", "about", "some",
            "most", "important", "known", "best", "such", "into", "also", "which",
            "modern", "physics", "space", "time"
        }
    }


def _extract_entity(text):
    matches = re.findall(r"(?:Dr\.?\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", text)
    candidates = []

    for match in matches:
        cleaned = match.replace(".", "").strip()
        if cleaned and len(cleaned.split()) >= 2:
            candidates.append(cleaned)

    return max(candidates, key=lambda item: len(item.split())) if candidates else ""


def _entity_tokens(text):
    entity = _extract_entity(text)
    return _tokenize(entity) if entity else set()


def _build_claim_query(claim, main_entity):
    entity = _extract_entity(claim) or main_entity
    keywords = [token for token in _tokenize(claim) if token not in _tokenize(entity)]
    keyword_query = " ".join(keywords[:6]).strip()

    if entity and keyword_query:
        return f"{entity} {keyword_query}".strip()
    if entity:
        return entity
    return claim


def _select_best_evidence(claim, document):
    sentences = nltk.sent_tokenize(document)
    claim_tokens = _tokenize(claim)

    best_index = -1
    best_score = -1

    for index, sentence in enumerate(sentences):
        sentence_tokens = _tokenize(sentence)
        overlap = len(claim_tokens & sentence_tokens)

        if overlap > best_score:
            best_score = overlap
            best_index = index

    if best_index == -1:
        return "", -1

    start = max(0, best_index - EVIDENCE_WINDOW_SENTENCES)
    end = min(len(sentences), best_index + EVIDENCE_WINDOW_SENTENCES + 1)
    return " ".join(sentence.strip() for sentence in sentences[start:end]), best_score


def _adjust_score_for_entity_match(claim, page_title, evidence, base_score):
    claim_entity_tokens = _entity_tokens(claim)

    if not claim_entity_tokens:
        return base_score

    title_tokens = _tokenize(page_title)
    evidence_tokens = _tokenize(evidence)

    title_match = bool(claim_entity_tokens & title_tokens)
    evidence_match = bool(claim_entity_tokens & evidence_tokens)

    adjusted = base_score

    if title_match or evidence_match:
        adjusted += ENTITY_MATCH_BONUS
    else:
        adjusted -= ENTITY_MISSING_PENALTY

    return adjusted


def _build_evidence_result(claim, query):
    wiki_data = retrieve_wikipedia(query)
    document = wiki_data.get("content", "")

    if not document:
        return {
            "page_title": wiki_data.get("title", ""),
            "search_results": wiki_data.get("results", []),
            "evidence": "",
            "score": -1,
            "source_query": query,
        }

    evidence, overlap_score = _select_best_evidence(claim, document)
    adjusted_score = _adjust_score_for_entity_match(
        claim,
        wiki_data.get("title", ""),
        evidence,
        overlap_score,
    )

    return {
        "page_title": wiki_data.get("title", ""),
        "search_results": wiki_data.get("results", []),
        "evidence": evidence,
        "score": adjusted_score,
        "source_query": query,
    }


def retrieve_evidence(claim, main_entity):
    candidates = []
    claim_query = _build_claim_query(claim, main_entity)

    if main_entity:
        candidates.append(_build_evidence_result(claim, main_entity))

    if claim_query and claim_query != main_entity:
        candidates.append(_build_evidence_result(claim, claim_query))

    candidates.append(_build_evidence_result(claim, claim))

    best = max(candidates, key=lambda item: item["score"])

    if best["score"] < EVIDENCE_MIN_OVERLAP and candidates:
        best = max(candidates[1:] or candidates, key=lambda item: item["score"])

    return {
        "page_title": best.get("page_title", ""),
        "search_results": best.get("search_results", []),
        "evidence": best.get("evidence", ""),
        "source_query": best.get("source_query", ""),
    }
