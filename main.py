import re

from claims.claim_extractor import extract_claims
from generation.llm_generator import generate_response
from scoring.scorer import (
    compute_score,
    get_evidence_summary,
    get_label_summary,
    get_verdict,
)
from verification.evidence_retriever import retrieve_evidence
from verification.nli_model import classify_nli


def extract_entities(query):
    ignore_prefixes = {"Describe", "What", "Who", "Explain", "Tell", "Give", "Write"}
    matches = re.findall(r"(?:Dr\.?\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", query)

    entities = []
    for match in matches:
        cleaned = match.replace(".", "").strip()
        if not cleaned:
            continue

        parts = cleaned.split()
        if parts[0] in ignore_prefixes:
            cleaned = " ".join(parts[1:]).strip()

        if cleaned and len(cleaned.split()) >= 2:
            entities.append(cleaned)

    return list(dict.fromkeys(entities))


def detect_main_entity(query):
    entities = extract_entities(query)
    return max(entities, key=lambda item: len(item.split())) if entities else query


def detect_entity_from_text(text, fallback):
    entities = extract_entities(text)
    return max(entities, key=lambda item: len(item.split())) if entities else fallback


def run_pipeline(query, response_override=None):
    response = response_override.strip() if response_override else generate_response(query)
    main_entity = detect_main_entity(query)

    if not response:
        return {
            "query": query,
            "main_entity": main_entity,
            "response": "",
            "claims": [],
            "verifications": [],
            "labels": [],
            "score": 0.0,
            "summary": get_label_summary([]),
            "verdict": "hallucinated",
            "error": "LLM returned empty response.",
        }

    claims = extract_claims(response)
    if response_override:
        main_entity = detect_entity_from_text(response, main_entity)

    verifications = []
    labels = []

    for claim in claims:
        evidence_data = retrieve_evidence(claim, main_entity)
        evidence_text = evidence_data.get("evidence", "")

        label = classify_nli(claim, evidence_text) if evidence_text else "no_evidence"
        labels.append(label)

        verifications.append({
            "claim": claim,
            "label": label,
            "evidence": evidence_text,
            "page_title": evidence_data.get("page_title", ""),
            "search_results": evidence_data.get("search_results", []),
            "source_query": evidence_data.get("source_query", ""),
        })

    score = compute_score(labels)
    summary = get_label_summary(labels)
    evidence_summary = get_evidence_summary(verifications)
    return {
        "query": query,
        "main_entity": main_entity,
        "response": response,
        "claims": claims,
        "verifications": verifications,
        "labels": labels,
        "score": score,
        "summary": summary,
        "evidence_summary": evidence_summary,
        "verdict": get_verdict(score, summary, evidence_summary),
        "error": "" if claims else "No claims extracted from the response.",
    }


def print_pipeline_result(result):
    print(f"\n[Query]: {result['query']}")
    print("[Main Entity]:", result["main_entity"])

    if result["error"] and not result["response"]:
        print("Error:", result["error"])
        return

    print("\n[LLM Response]:\n", result["response"])

    if result["error"] and not result["claims"]:
        print("\n[Warning]:", result["error"])
        return

    print("\n[Claims]:")
    for claim in result["claims"]:
        print("-", claim)

    print("\n[Verification]:")
    for item in result["verifications"]:
        print(f"\nChecking Claim: {item['claim']}")
        print("Search Results:", item["search_results"])
        print("Page Used:", item["page_title"])
        print("Retrieved With:", item["source_query"])
        print("Evidence used:", item["evidence"] or "No evidence found")
        print("Label:", item["label"])

    print(f"\n[Hallucination Score]: {result['score']:.2f}")
    print("[Label Summary]:", result["summary"])
    print("[Evidence Summary]:", result["evidence_summary"])
    print("[Final Verdict]:", result["verdict"])


if __name__ == "__main__":
    query = input("Enter your query: ")
    print_pipeline_result(run_pipeline(query))
