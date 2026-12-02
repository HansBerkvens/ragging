import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434"
EBMED_MODEL = "nomic-embed-text"
CHAT_MODEl = "qwen3:4b-instruct"
CHUNK_VECTORS, CHUNKS = None, None

def embed(txts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EBMED_MODEL, "input": txts})
    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    print(f'{prompt = }')
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEl,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    return r.json()["message"]["content"]


def create_chunks():
    global CHUNK_VECTORS, CHUNKS
    CHUNKS = []
    for file in Path("docs").glob("*.md"):
        CHUNKS += [p.strip().lstrip("- ") for p in file.read_text(encoding="utf-8").split("\n") if p.strip()]

    CHUNK_VECTORS = embed(CHUNKS)
    print(f'Indexed {len(CHUNKS)} chunks')


def retrieve_context(question: str, k=3):
    global CHUNK_VECTORS, CHUNKS
    q = embed([question])[0]
    scores = CHUNK_VECTORS @ q / (np.linalg.norm(CHUNK_VECTORS, axis=1) * np.linalg.norm(q))
    return [CHUNKS[i] for i in np.argsort(scores)[::-1][:k]]


def full_rag(question: str):
    context = retrieve_context(question)
    prompt = f"""Answer the question using ONLY the context below."
"If the answer isn't in the context, say "I don't know.

Context:
{"\n\n".join(context)}

Question: {question}"""
    print(f'You asked the question: "{question}"')
    print(f'The bot answered:')
    print(ask_llm(prompt))

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
# ollama pull nomic-embed-text
# ollama pull qwen3:4b-instruct
# pip install requests numpy uv

if __name__ == '__main__':
    create_chunks()
    print(ask_llm("What is the capital of North Holland, the Netherlands?"))

    prompt = "Are birds good pets?"
    full_rag(prompt)




