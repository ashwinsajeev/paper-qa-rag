from pathlib import Path
from pypdf import PdfReader

def chunk_text(text, size=80, overlap=15):
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks

def load_chunks(folder="data/papers"):
    chunks = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            for text in chunk_text(page.extract_text() or ""):
                chunks.append({"text": text, "file": pdf.name, "page": page_no})
    return chunks

def build_index(chunks, out_dir="index"):
    import json
    import faiss
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]

    too_long = sum(
        len(model.tokenizer(t)["input_ids"]) > model.max_seq_length
        for t in texts
    )
    print(
        f"Chunks over {model.max_seq_length} tokens: "
        f"{too_long}/{len(texts)}"
    )

    emb = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    faiss.write_index(index, str(out / "index.faiss"))

    (out / "chunks.json").write_text(
        json.dumps(chunks),
        encoding="utf-8"
    )

    print("Saved", index.ntotal, "vectors to", out)


if __name__ == "__main__":
    build_index(load_chunks())