import pandas as pd
import numpy as np
import logging

from util import coerce_list, set_logging
from config import INDEX_FILE, EMBED_MODEL, LOGS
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

def retrieve(question, k: int = 5) -> list[int]:
    q = embed_query(question)
    scores = pd.Series(matrix @ q)
    scores = scores.sort_values(ascending=False)
    rows = list(scores.index)[:k]
    logger.info(f'Question: {question}')
    logger.info(f'Retrieved chunks: {"\n---\n".join((df.loc[rows, 'chunk_id'] + ' (score: ' + scores.loc[rows].astype('str') + ')' + '\n' + df.loc[rows, 'text']).tolist())}')
    return rows


def answer(question):
    rows = retrieve(question)
    context = "\n\n".join((df.loc[rows, 'chunk_id'] + '\n' + df.loc[rows, 'text']).tolist())

    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know".

Context:
{context}

Question: {question}"""

    response = ask_llm(prompt)
    logger.info(f'Response:\n{response}')
    return response


if __name__ == '__main__':
    set_logging(LOG_FILE)
    _ = answer('Which tools do you have experience with?')
    _ = answer(question = 'What machine learning experience do you have?')
    # answer('how did you travel to work?')






