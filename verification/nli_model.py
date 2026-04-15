import re

import nltk
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    NLI_AUTO_ENTAILMENT_OVERLAP,
    NLI_MAX_UNSUPPORTED_CLAIM_RATIO,
    NLI_MIN_CONTRADICTION_OVERLAP,
    NLI_SOFT_ENTAILMENT_OVERLAP,
)

MODEL_NAME = "facebook/bart-large-mnli"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)


def normalize_for_matching(text):
    return {
        token
        for token in re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
        if token not in {
            "this", "that", "with", "from", "were", "their", "about", "some",
            "most", "important", "known", "best", "such", "into", "also", "which",
            "modern", "physics", "space", "time"
        }
    }


def token_overlap_ratio(claim, evidence):
    claim_tokens = normalize_for_matching(claim)
    evidence_tokens = normalize_for_matching(evidence)

    if not claim_tokens:
        return 0.0

    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def unsupported_claim_ratio(claim, evidence):
    claim_tokens = normalize_for_matching(claim)
    evidence_tokens = normalize_for_matching(evidence)

    if not claim_tokens:
        return 0.0

    unsupported = claim_tokens - evidence_tokens
    return len(unsupported) / len(claim_tokens)


def has_conflicting_keywords(claim, evidence):
    claim_tokens = normalize_for_matching(claim)
    evidence_tokens = normalize_for_matching(evidence)

    conflict_pairs = [
        ({"artificial", "manmade", "constructed"}, {"natural", "strait"}),
        ({"canal"}, {"strait"}),
        ({"freshwater", "river"}, {"saltwater", "sea", "gulf", "ocean"}),
        ({"tunnel", "railway"}, {"shipping", "waterway"}),
    ]

    for claim_side, evidence_side in conflict_pairs:
        if (claim_tokens & claim_side) and (evidence_tokens & evidence_side):
            return True

    return False


def get_relevant_sentence(claim, evidence):
    if not evidence:
        return ""

    # Retrieval already returns a compact evidence window.
    if len(nltk.sent_tokenize(evidence)) <= 3:
        return evidence.strip()

    sentences = nltk.sent_tokenize(evidence)
    claim_words = normalize_for_matching(claim)

    best_sent = ""
    max_overlap = -1

    for sent in sentences:
        sent_words = normalize_for_matching(sent)
        overlap = len(claim_words & sent_words)

        if overlap > max_overlap:
            max_overlap = overlap
            best_sent = sent

    return best_sent.strip() if best_sent else evidence[:200]


def classify_nli(claim, evidence):
    if not evidence:
        return "neutral"

    evidence_sent = get_relevant_sentence(claim, evidence)
    print("Evidence used:", evidence_sent)
    overlap_ratio = token_overlap_ratio(claim, evidence_sent)
    unsupported_ratio = unsupported_claim_ratio(claim, evidence_sent)

    inputs = tokenizer(evidence_sent, claim, return_tensors="pt", truncation=True)

    with torch.no_grad():
        logits = model(**inputs).logits

    label_id = int(torch.argmax(logits, dim=-1)[0])
    label = model.config.id2label[label_id].lower()

    if has_conflicting_keywords(claim, evidence_sent) and overlap_ratio >= NLI_MIN_CONTRADICTION_OVERLAP:
        return "contradiction"

    if overlap_ratio >= NLI_AUTO_ENTAILMENT_OVERLAP and unsupported_ratio <= NLI_MAX_UNSUPPORTED_CLAIM_RATIO:
        return "entailment"

    if "entailment" in label and unsupported_ratio <= NLI_MAX_UNSUPPORTED_CLAIM_RATIO:
        return "entailment"
    if (
        overlap_ratio >= NLI_SOFT_ENTAILMENT_OVERLAP
        and unsupported_ratio <= NLI_MAX_UNSUPPORTED_CLAIM_RATIO
        and "contradiction" not in label
    ):
        return "entailment"
    if "contradiction" in label and overlap_ratio >= NLI_MIN_CONTRADICTION_OVERLAP:
        return "contradiction"
    return "neutral"
