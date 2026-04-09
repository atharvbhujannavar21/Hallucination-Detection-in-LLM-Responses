from nltk.tokenize import sent_tokenize

def extract_claims(text):
    sentences = sent_tokenize(text)
    claims = []

    for s in sentences:
        s = s.strip()

        # skip bad sentences
        if "?" in s or len(s.split()) < 6:
            continue

        # 🔥 avoid broken splits
        if s.startswith(("and ", "or ", "but ")):
            continue

        claims.append(s)

    return claims