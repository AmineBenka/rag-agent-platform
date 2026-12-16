import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from search import search

load_dotenv()

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_API_KEY = os.environ["LLM_API_KEY"]
LLM_MODEL = os.environ["LLM_MODEL"]

SYSTEM_PROMPT = """You are an assistant that answers questions about course documents.
Answer only using the provided context.
If the answer is not in the context, say that you don't know (always in the same language as the question).
Cite your sources using the format [source p.page].
Answer in the same language as the question."""


def build_context(hits):
    blocks = []
    for hit in hits:
        blocks.append(f"[{hit['source']} p.{hit['page']}]\n{hit['text']}")
    return "\n\n".join(blocks)


def answer(question, k=3):
    hits = search(question, k=k)
    context = build_context(hits)

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
    )
    return response.choices[0].message.content, hits


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    text, hits = answer(question, k=3)
    print(text)
    print("\nRetrieved chunks:")
    for hit in hits:
        print(f"- {hit['source']} p.{hit['page']} (distance={hit['distance']:.3f})")