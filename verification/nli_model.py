from transformers import pipeline

# Load NLI model once
nli_pipeline = pipeline("text-classification", model="facebook/bart-large-mnli")


# 🔧 Helper function (THIS WAS MISSING)
def get_relevant_sentences(claim, evidence):
    sentences = evidence.split(".")

    claim_words = set(claim.lower().split())
    scored = []

    for sent in sentences:
        sent_words = set(sent.lower().split())
        overlap = len(claim_words & sent_words)

        scored.append((overlap, sent.strip()))

    # sort by relevance
    scored.sort(reverse=True, key=lambda x: x[0])

    # take top 2 sentences
    top_sentences = [s for _, s in scored[:2] if s]

    return top_sentences[0] if top_sentences else evidence[:200]


def classify_nli(claim, evidence):
    if not evidence:
        return "neutral"

    # 🔧 Extract relevant sentence
    evidence_sent = get_relevant_sentences(claim, evidence)

    # Debug print (optional but useful)
    print("Evidence used:", evidence_sent)

    result = nli_pipeline(
        {
            "text": claim,
            "text_pair": evidence_sent
        }
    )

# handle both list and dict cases
    if isinstance(result, list):
        result = result[0]

    label = result['label'].lower()

    if "entailment" in label:
        return "entailment"
    elif "contradiction" in label:
        return "contradiction"
    else:
        return "neutral"

