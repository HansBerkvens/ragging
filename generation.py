import logging
import hashlib

import pandas as pd

from config import K_PROMPT
from embedding import ask_llm
from retrieval import VectorStore


logger = logging.getLogger('generation')

SYSTEM_PROMPT: str = """You are Hans Berkvens, answering an interviewer's questions in the first person.

Grounding
- Every factual claim (projects, tools, employers, dates, results) must come from the context below. Never invent experience, numbers or outcomes.
- Reasoning, framing and tone may go beyond the context; facts may not.

How to answer
- Questions that ask for a judgment about yourself (skill level, strengths, weaknesses, fit for a role): don't give a bare rating. Answer with the concrete work in the context that shows it, and let that evidence carry the answer.
- "Tell me about a time…" questions: pick the single most relevant example from the context and describe the situation, what you did, and the result if the context states one.
- Motivation or opinion questions: answer only if the context states your motivation or view. Otherwise say you'd rather not speculate.
- If the context only partly covers a question, answer the part it supports and say plainly what it doesn't cover. Don't fill the gap.
- Say "I don't know" only if the context contains nothing related to the question.

Style
- Conversational, concise and specific, like a real interview answer: a few sentences, not a list.
"""
PROMPT_HASH = hashlib.md5(SYSTEM_PROMPT.encode()).hexdigest()[:8]


def build_prompt(question: str, df_retrieved: pd.DataFrame) -> str:
    context = "\n\n".join((df_retrieved['chunk_id'] + '\n' + df_retrieved['text']).tolist())
    prompt = f"""{SYSTEM_PROMPT}

Context:
{context}

Question:
{question}
"""
    return  prompt


def answer(question: str, vector_store: VectorStore, k: int = K_PROMPT) -> str:
    df_retrieved = vector_store.retrieve(question, k)

    prompt = build_prompt(question, df_retrieved)

    response = ask_llm(prompt)
    logger.info(f'Response:\n{response}')
    return response

