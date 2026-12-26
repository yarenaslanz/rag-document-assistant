import re
import unicodedata

def clean_text(text:str)-> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(text:str, size: int=180, overlap:int=30) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("overelap must be >= 0 and <size")

    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))

        if start + size >= len(words):
            break
    return chunks