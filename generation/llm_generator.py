from groq import Groq
import os
from config import MODEL_NAME, TEMPERATURE, MAX_TOKENS

from dotenv import load_dotenv
load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """
You are a factual assistant.

Instructions:
- Answer ONLY using the provided context
- Do NOT ask questions
- Do NOT say "I don't know"
- Write clear, factual, declarative sentences
"""

def generate_response(query, context):

    prompt = f"""
Context:
{context}

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )

    return response.choices[0].message.content.strip()