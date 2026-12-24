from functools import lru_cache
from sentence_transformers import SentenceTransformer
import chromadb

MODEL_NAME = "intfloat/e5-small-v2"

@lru_cache
def get_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


"""persistent client diske yazar."""
@lru_cache
def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")
    return client.get_or_create_collection("documents", configuration=
                                           {"hnsw": {"space": "cosine"}})


"""adding prefix. E5 models expect; 'query' or 'passage.'"""
def embed(texts: list[str], kind: str) -> list[list[float]]:
    prefixed = []
    for t in texts:
        prefixed.append(f"{kind}: {t}")
    return get_model().encode(prefixed, normalize_embeddings=True).tolist()

def search(query: str, k: int=5) -> list[dict]:
    result = get_collection().query(query_embeddings=embed([query], "query"), n_results=k)
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]

    results = []
    for doc, meta, dist in zip(docs, metas, dists):
       results.append({
          "text": doc,
          "source": meta["source"],
         "page": meta["page"],
         "score": 1 - dist,
      })
    return results
