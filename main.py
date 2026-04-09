from retrieval.wiki_retriever import retrieve_wikipedia
from generation.llm_generator import generate_response
from claims.claim_extractor import extract_claims
from verification.evidence_retriever import retrieve_evidence
from verification.nli_model import classify_nli
from scoring.scorer import compute_score


# 🔧 Clean query (VERY IMPORTANT)
def clean_query(query):
    query = query.lower()
    query = query.replace("tell me about", "")
    query = query.replace("who is", "")
    query = query.strip()
    return query.title()


def run_pipeline(query):
    print(f"\n[Query]: {query}")

    # 🔧 Step 0: Clean query
    clean_q = clean_query(query)
    print("[Cleaned Query]:", clean_q)

    # ==============================
    # Step 1: Retrieval (RAG)
    # ==============================
    context = retrieve_wikipedia(clean_q)

    if not context:
        print("\n❌ No context retrieved. Aborting.")
        return 0.0

    print("\n[Context Retrieved]:\n", context[:500])

    # 🚨 Sanity check (IMPORTANT)
    if clean_q.lower().split()[0] not in context.lower():
        print("\n⚠️ WARNING: Retrieved context may be incorrect!")

    # ==============================
    # Step 2: Generation
    # ==============================
    response = generate_response(clean_q, context)

    if not response:
        print("\n❌ LLM returned empty response.")
        return 0.0

    print("\n[LLM Response]:\n", response)

    # ==============================
    # Step 3: Claim Extraction
    # ==============================
    claims = extract_claims(response)

    if not claims:
        print("\n❌ No valid claims extracted.")
        return 0.0

    print("\n[Claims]:")
    for c in claims:
        print("-", c)

    # ==============================
    # Step 4: Verification
    # ==============================
    labels = []
    print("\n[Verification]:")

    for claim in claims:
        print(f"\n🔍 Checking Claim: {claim}")

        evidence = retrieve_evidence(claim, clean_q)

        if not evidence:
            print("⚠️ No evidence found → marking as neutral")
            labels.append("neutral")
            continue

        label = classify_nli(claim, evidence)

        print("Label:", label)

        labels.append(label)

    # ==============================
    # Step 5: Scoring
    # ==============================
    score = compute_score(labels)

    print(f"\n[Hallucination Score]: {score:.2f}")

    # ==============================
    # Final Interpretation
    # ==============================
    if score >= 0.8:
        print("✅ Response is factually correct")
    elif score >= 0.5:
        print("⚠️ Response is mostly correct (minor uncertainty)")
    elif score >= 0.25:
        print("⚠️ Response is partially grounded")
    else:
        print("❌ Response is hallucinated")


# ==============================
# ENTRY POINT
# ==============================
if __name__ == "__main__":
    query = input("Enter your query: ")
    run_pipeline(query)