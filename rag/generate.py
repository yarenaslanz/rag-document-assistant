import sys

import ollama

from rag.store import search

LLM_MODEL = "llama3.2:3b"

SYSTEM_PROMPT = """Answer the question using only the numbered context passages.
Cite the passages you used, like [1] or [2].
If the context does not contain the answer, reply exactly:
I could not find this in the documents."""


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {hit['text']}" for i, hit in enumerate(hits, start=1))


def answer(question: str, k: int = 5) -> dict:
    hits = search(question, k)
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}",
            },
        ],
        options={"temperature": 0, "num_ctx": 4096},
    )
    return {
        "answer": response.message.content,
        "sources": [
            {"id": i, "source": hit["source"], "page": hit["page"]}
            for i, hit in enumerate(hits, start=1)
        ],
        "input_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
    }


if __name__ == "__main__":
    result = answer(sys.argv[1])
    print(result["answer"], "\n")
    for s in result["sources"]:
        print(f"[{s['id']}] {s['source']}, p. {s['page']}")
    print(f"\nTokens: {result['input_tokens']} in, {result['output_tokens']} out")