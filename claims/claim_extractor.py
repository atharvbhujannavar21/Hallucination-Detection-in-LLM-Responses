from nltk.tokenize import sent_tokenize
import re

def extract_claims(text):
    sentences = sent_tokenize(text)
    claims = []

    for s in sentences:
        s = s.strip()

        # ❌ Remove markdown / headings
        if s.startswith("**") or s.endswith("**"):
            continue

        # ❌ Remove very short text
        if len(s.split()) < 5:
            continue

        # ❌ Remove incomplete phrases
        if not s.endswith("."):
            continue

        # ❌ Remove weird fragments
        if re.match(r'^[^a-zA-Z]*$', s):
            continue

        claims.append(s)

    return claims