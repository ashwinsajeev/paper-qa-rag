import sys

from src.retriever import Retriever
from src.generator import generate


def answer(question, retriever, k=4):
    passages = retriever.search(question, k)

    result = {
        "answer": generate(question, passages),
        "sources": [
            {
                "file": p["file"],
                "page": p["page"]
            }
            for p in passages
        ]
    }

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m src.rag "your question"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = answer(question, Retriever())

    print("\nAnswer:\n")
    print(result["answer"])

    print("\nRetrieved sources:")
    for source in result["sources"]:
        print(f"- {source['file']}, page {source['page']}")