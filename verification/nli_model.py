from transformers import pipeline
import nltk

nli_pipeline = pipeline("text-classification", model="facebook/bart-large-mnli")


# 🔥 Normalize claim (IMPORTANT FIX)
def normalize_claim(claim):
    remove_words = [
        "renowned", "groundbreaking", "revolutionized",
        "our understanding", "the universe",
        "significantly", "major", "important"
    ]

    claim = claim.lower()

    for w in remove_words:
        claim = claim.replace(w, "")

    return claim.strip()


# 🔥 Better sentence selection
def get_relevant_sentence(claim, evidence):
    sentences = nltk.sent_tokenize(evidence)

    claim_words = set(claim.lower().split())

    best_sent = ""
    max_overlap = 0

    for sent in sentences:
        sent_words = set(sent.lower().split())
        overlap = len(claim_words & sent_words)

        if overlap > max_overlap:
            max_overlap = overlap
            best_sent = sent

    return best_sent.strip() if best_sent else evidence[:200]


def classify_nli(claim, evidence):
    if not evidence:
        return "neutral"

    # 🔥 normalize claim BEFORE NLI
    claim = normalize_claim(claim)

    evidence_sent = get_relevant_sentence(claim, evidence)
    print("Evidence used:", evidence_sent)

    result = nli_pipeline({
        "text": claim,
        "text_pair": evidence_sent
    })

    if isinstance(result, list):
        result = result[0]

    label = result['label'].lower()

    if "entailment" in label:
        return "entailment"
    elif "contradiction" in label:
        return "contradiction"
    else:
        return "neutral"