import logging
import requests

import numpy as np

from config import OLLAMA, EMBED_MODEL, CHAT_MODEL, EMBED_TIMEOUT, CHAT_TIMEOUT, BATCH_SIZE, N_EMBEDDING_COLUMNS, EMBED_DOCUMENTS_PREFIX, EMBED_QUERY_PREFIX, MODEL_TEMPERATURE

logger = logging.getLogger('embeddings')

def embed(txts: list[str]):
    """
    turns a list of strings into an embedding each.
    Returns in the same order.
    """
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": txts}, timeout=EMBED_TIMEOUT)
    r.raise_for_status()
    return np.array(r.json()["embeddings"])


def embed_documents(txts: list[str]):
    if not txts:
        logger.error(errmsg:=f'function "embed_documents" was called with an empty txts argument')
        raise ValueError(errmsg)

    adjusted_txts = [f'{EMBED_DOCUMENTS_PREFIX}{txt}' for txt in txts]
    batches = [adjusted_txts[i:i+BATCH_SIZE] for i in range(0, len(adjusted_txts), BATCH_SIZE)]
    embeddings = []
    for i, batch in enumerate(batches, 1):
        embeddings.append(embed(batch))
        logger.info(f'Embedded batch {i} / {len(batches)}')

    result = np.vstack(embeddings)

    if result.shape[1] != N_EMBEDDING_COLUMNS:
        logger.error(errmsg:=f'Shape of embedding is {result.shape}, expected {N_EMBEDDING_COLUMNS} columns.')
        raise ValueError(errmsg)

    return result


def embed_query(txt: str):
    txt = txt.strip()
    if not txt:
        logger.error(errmsg:=f'function "embed_query" was called with an empty txt argument')
        raise ValueError(errmsg)

    return embed([f'{EMBED_QUERY_PREFIX}{txt}'])[0]


def ask_llm(prompt: str, system_prompt: str) -> str:
    """
    Runs a prompt through the ollama chat, with ``system_prompt`` as the system message.
    Returns the answer by ollama.
    """
    logger.info(f'{prompt = }')
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": MODEL_TEMPERATURE}
        },
        timeout=CHAT_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]
