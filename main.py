from generation.llm_generator import generate_response
from claims.claim_extractor import extract_claims
from verification.evidence_retriever import retrieve_evidence
from verification.nli_model import classify_nli
from scoring.scorer import compute_score


# 🔥 Extract entity
def extract_entities(query):
    import re

    words = re.findall(r'[A-Z][a-z]+', query)

    ignore = ["Describe", "What", "Who", "Explain", "Tell"]
    words = [w for w in words if w not in ignore]

    entities = []

    i = 0
    while i < len(words) - 1:
        entities.append(words[i] + " " + words[i+1])
        i += 2

    return entities


def run_pipeline(query):
    print(f"\n[Query]: {query}")

    # ==============================
    # Extract main entity
    # ==============================
    entities = extract_entities(query)

    if entities:
        print("[Extracted Entities]:", entities)
        clean_q = entities[0]
    else:
        clean_q = query

    print("[Main Entity]:", clean_q)

    # ==============================
    # Step 1: LLM (FREE)
    # ==============================
    response = generate_response(query)

    if not response:
        print("❌ LLM returned empty response.")
        return

    print("\n[LLM Response]:\n", response)

    # ==============================
    # Step 2: Claim Extraction
    # ==============================
    claims = extract_claims(response)

    if not claims:
        print("⚠️ No claims extracted")
        return

    print("\n[Claims]:")
    for c in claims:
        print("-", c)

    # ==============================
    # Step 3: Verification
    # ==============================
    labels = []
    print("\n[Verification]:")

    for claim in claims:
        print(f"\n🔍 Checking Claim: {claim}")

        # 🔥 Entity-based retrieval
        evidence = retrieve_evidence(claim, clean_q)

        if not evidence:
            print("⚠️ No evidence found → neutral")
            labels.append("neutral")
            continue

        label = classify_nli(claim, evidence)

        print("Label:", label)
        labels.append(label)

    # ==============================
    # Step 4: Scoring
    # ==============================
    score = compute_score(labels)

    print(f"\n[Hallucination Score]: {score:.2f}")

    print("\n[Label Summary]:")
    print("Entailment:", labels.count("entailment"))
    print("Neutral:", labels.count("neutral"))
    print("Contradiction:", labels.count("contradiction"))

    # ==============================
    # Final Result
    # ==============================
    if score >= 0.8:
        print("✅ Response is factually correct")
    elif score >= 0.5:
        print("⚠️ Response is mostly correct")
    else:
        print("❌ Response is hallucinated")


if __name__ == "__main__":
    query = input("Enter your query: ")
    run_pipeline(query)