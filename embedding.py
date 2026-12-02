from pathlib import Path
import logging
import sys
import requests

import numpy as np
import pandas as pd

START_TIME = pd.Timestamp.now()
PATH = Path(__file__).resolve().parent
DOCS = PATH / 'docs'
LOGS = PATH / 'logs'
LOGS.mkdir(exist_ok=True)
LOG_FILE = LOGS / f"embeddings_{START_TIME.strftime('%Y-%m-%d__%H%M%S')}.log"
OLLAMA = "http://localhost:11434"
EBMED_MODEL = "nomic-embed-text"
CHAT_MODEl = "qwen3:4b-instruct"

BATCH_SIZE = 16
EMBEDDING_COLUMNS = 768
logger = logging.getLogger('embeddings')

def set_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s\t\t%(levelname)s %(name)s: %(message)s',
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )

def embed(txts: list[str]):
    """
    turns a list of strings into an embedding each.
    Returns in the same order.
    """
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EBMED_MODEL, "input": txts})
    r.raise_for_status()
    return np.array(r.json()["embeddings"])

def embed_documents(txts: list[str]):
    adjusted_txts = [f'search_document: {txt}' for txt in txts]
    batches = [adjusted_txts[i:i+BATCH_SIZE] for i in range(0, len(adjusted_txts), BATCH_SIZE)]
    embeddings = []
    for i, batch in enumerate(batches, 1):
        embeddings.append(embed(batch))
        logging.info(f'Embedded batch {i} / {len(batches)}')

    if not embeddings:
        logger.error(errmsg:=f'Embeddings came back empty')
        raise ValueError(errmsg)

    result = np.vstack(embeddings)

    if result.shape[1] != EMBEDDING_COLUMNS:
        logger.error(errmsg:=f'Shape of embedding is {result.shape}, expected {EMBEDDING_COLUMNS} columns.')
        raise ValueError(errmsg)

    return result




def ask_llm(prompt):
    """
    Runs a prompt through the ollama chat.
    Returns the answer by ollama.
    """
    logger.info(f'{prompt = }')
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEl,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    })
    return r.json()["message"]["content"]