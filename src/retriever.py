import json
import sys
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, index_dir="index"):
        index_dir = Path(index_dir)

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.index = faiss.read_index(
            str(index_dir / "index.faiss")
        )

        self.chunks = json.loads(
            (index_dir / "chunks.json").read_text(encoding="utf-8")
        )

    def search(self, question, k=4):
        q = self.model.encode(
            [question],
            normalize_embeddings=True
        )

        scores, ids = self.index.search(q, k)

        return [
            {**self.chunks[i], "score": float(score)}
            for score, i in zip(scores[0], ids[0])
            if i != -1
        ]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python src/retriever.py "your question"')
        sys.exit(1)

    retriever = Retriever()

    for result in retriever.search(sys.argv[1]):
        print(
            f"\n[{result['score']:.3f}] "
            f"{result['file']} p.{result['page']}\n"
            f"{result['text'][:500]}"
        )