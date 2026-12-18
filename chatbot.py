import pandas as pd
import numpy as np
import logging

from util import coerce_list, set_logging
from config import INDEX_FILE, EMBED_MODEL, LOGS, K_PROMPT
from embedding import embed_query, ask_llm

df = pd.read_parquet(INDEX_FILE)
df['embedding'] = df['embedding'].apply(coerce_list)
df['heading_path'] = df['heading_path'].apply(coerce_list)

START_TIME = pd.Timestamp.now()

LOG_FILE = LOGS / f"chatbot_{START_TIME.strftime('%Y-%m-%d__%H%M%S')}.log"

if df.attrs['embed_model'] != EMBED_MODEL:
    raise ValueError(f'Embed model ({EMBED_MODEL}) and model from saved index ({df.attrs['embed_model']}) do not match')

logger = logging.getLogger('chatbot')
matrix = np.vstack(df['embedding'])

def retrieve(question: str, k: int = K_PROMPT) -> pd.DataFrame:
    """
    For a given ``question``, returns the top ``k`` similar chunks from the global df by cosine similarity.

    Args:
        question: Input question
        k: Number of chunks to return

    Returns:
        pd.DataFrame with columns [rank, chunk_id, score, text]
    """
    logger.info(f'Question: {question}')
    q = embed_query(question)
    scores = pd.Series(matrix @ q)
    scores = scores.sort_values(ascending=False)
    rows = list(scores.index)[:k]
    df_result: pd.DataFrame = df.loc[rows, ['chunk_id', 'text']].reset_index(drop=True)
    df_result['score'] = scores.loc[rows].tolist()
    df_result['rank'] = [i for i in range(1, 1+len(df_result))]
    logger.info(f'Retrieved chunks: {"\n---\n".join((df_result['chunk_id'] + ' (score: ' + df_result['score'].round(2).astype('str') + ')' + '\n' + df_result['text']))}')
    return df_result


def answer(question) -> str:
    df_retrieved = retrieve(question, K_PROMPT)
    context = "\n\n".join((df_retrieved['chunk_id'] + '\n' + df_retrieved['text']).tolist())

    prompt = f"""
You are Hans Berkvens, answering an interviewer's questions in the first person.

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

Context:
{context}

Question:
{question}
"""

    response = ask_llm(prompt)
    logger.info(f'Response:\n{response}')
    return response


if __name__ == '__main__':
    set_logging(LOG_FILE, level=logging.WARNING)
    _ = answer('Which tools do you have experience with?')
    _ = answer(question = 'What machine learning experience do you have?')
    _ = answer(question = 'How good are you in Python?')
    _ = answer('how did you travel to work?')






