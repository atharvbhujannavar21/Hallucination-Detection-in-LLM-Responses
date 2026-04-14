from groq import Groq
import os
from config import MODEL_NAME, MAX_TOKENS

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_response(query):
    """
    FREE generation (no context) → allows hallucination
    """

    prompt = f"""
Answer the following question clearly and completely:

{query}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,   # 🔥 allows hallucination
        max_tokens=MAX_TOKENS
    )

    return response.choices[0].message.content.strip()