import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

PROMPT = """Answer the question using only the context below.

If the answer is not in the context, say "I don't know".

Cite sources as [file, page].

Context:
{context}

Question: {question}
"""


def generate(question, passages):
    context = "\n\n".join(
        f"[{p['file']}, page {p['page']}]\n{p['text']}"
        for p in passages
    )

    client = genai.Client()

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        contents=PROMPT.format(
            context=context,
            question=question
        ),
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text