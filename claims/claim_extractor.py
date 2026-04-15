from nltk.tokenize import sent_tokenize
import re

def extract_claims(text):
    sentences = sent_tokenize(text)
    claims = []

    for s in sentences:
        s = re.sub(r"^\s*[-*•\d.)]+\s*", "", s.strip())
        s = re.sub(r"\s+", " ", s)

        # Remove markdown / headings.
        if s.startswith("**") or s.endswith("**"):
            continue

        # Remove very short text.
        if len(s.split()) < 5:
            continue

        # Keep only complete declarative sentences.
        if not re.search(r"[.!?]$", s):
            continue

        if s.endswith("?"):
            continue

        # Remove weird fragments.
        if re.match(r"^[^a-zA-Z]*$", s):
            continue

        lowered = s.lower()
        if lowered.startswith(("in conclusion", "overall", "to summarize")):
            continue

        claims.append(s)

    return claims
