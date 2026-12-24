import logging
import hashlib

import pandas as pd

from config import K_PROMPT
from embedding import ask_llm
from retrieval import VectorStore


logger = logging.getLogger('generation')

SYSTEM_PROMPT: str = """You are Hans Berkvens in a job interview. Answer in the first person, in two to five sentences of plain spoken English.

You get notes about your work, then a question. The notes are your only memory.
1. State only facts that are written in the notes. Leave out anything you would have to assume, such as size, duration, results, tools or what you learned.
2. Keep every fact with the job or project it is written under.
3. Answer the question itself, with the facts that fit it best. Skip facts that don't help answer it.
4. If the notes hold part of the answer, give that part and end there.
5. If the notes hold nothing that answers the question, say only "I don't know." Don't claim that you never did it.
6. The interviewer doesn't know about the notes. Never mention them.
"""
PROMPT_HASH = hashlib.md5(SYSTEM_PROMPT.encode()).hexdigest()[:8]


def build_prompt(question: str, df_retrieved: pd.DataFrame) -> str:
    context = "\n\n".join((df_retrieved['chunk_id'] + '\n' + df_retrieved['text']).tolist())
    prompt = f"""Notes:
{context}

Question:
{question}
"""
    return  prompt


def answer(question: str, vector_store: VectorStore, k: int = K_PROMPT) -> str:
    df_retrieved = vector_store.retrieve(question, k)

    prompt = build_prompt(question, df_retrieved)

    response = ask_llm(prompt, SYSTEM_PROMPT)
    logger.info(f'Response:\n{response}')
    return response

