import os

from config import MAX_TOKENS, MODEL_NAME, TEMPERATURE


def generate_response(query):
    """Generate an unconstrained answer so the verifier has something to audit."""
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError(
            "The `groq` package is not installed. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("`GROQ_API_KEY` is not set in your environment.")

    client = Groq(api_key=api_key)

    prompt = f"""
Answer the following question in plain factual prose.
Do not use bullet points, markdown, or headings.
Prefer concrete claims over vague statements.

{query}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )

    return response.choices[0].message.content.strip()
