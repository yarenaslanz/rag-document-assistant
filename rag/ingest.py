from pathlib import Path

from pypdf import PdfReader

from rag.chunking import chunk_text, clean_text
from rag.store import embed, get_collection


def ingest_pdf(path: Path) -> int:
    ids, texts, metas = [], [], []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        for i, chunk in enumerate(chunk_text(clean_text(page.extract_text() or ""))):
            ids.append(f"{path.name}:p{page_no}:c{i}")
            texts.append(chunk)
            metas.append({"source": path.name, "page": page_no})
    if not texts:
        return 0  # probably a scanned PDF; OCR is on the roadmap
    collection = get_collection()
    collection.delete(where={"source": path.name})  # avoid stale chunks on re-ingest
    collection.add(
        ids=ids, documents=texts, metadatas=metas, embeddings=embed(texts, "passage")
    )
    return len(texts)


if __name__ == "__main__":
    for pdf in sorted(Path("data").glob("*.pdf")):
        print(f"{pdf.name}: {ingest_pdf(pdf)} chunks")