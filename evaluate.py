import pandas as pd
import numpy as np
import logging

from retrieval import VectorStore
from config import EVAL, LOGS
from embedding import embed_query
from util import coerce_list, set_logging

QUESTIONS_FILE = EVAL / 'questions.csv'
K_VALUES = [1, 3, 5]

CHUNK_ID_MAPPER = dict(zip(vector_store.df.index, vector_store.df['chunk_id']))
CHUNK_ID_MAPPER_INV = dict(zip(vector_store.df['chunk_id'], vector_store.df.index))

logger = logging.getLogger('evaluate')


def load_questions(path = QUESTIONS_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """

    Args:
        path: file path for the evaluation questions. Should read as csv and contain these columns:
                ['question', 'type', 'expected_chunk_ids']

    Returns:
        df_q: pd.DataFrame as loaded from path. chunk_ids coerced to list by splitting on '|'
        df_e: pd.DataFrame of df_q, exploded on expected_chunk_ids (renamed to chunk_id)

    """

    df_q = pd.read_csv(path ,keep_default_na=False)
    df_q['expected_chunk_ids'] = (df_q['expected_chunk_ids'].str.split('|')).apply(coerce_list)
    df_q['expected_chunk_id_nums'] = df_q['expected_chunk_ids'].apply(lambda ids: [CHUNK_ID_MAPPER_INV[_id] for _id in ids if _id])

    df_e: pd.DataFrame = df_q.loc[df_q['expected_chunk_ids'].apply(len) > 0]  # type: ignore
    df_e = df_e.rename(columns={'expected_chunk_ids': 'chunk_id'}).explode('chunk_id')[['question', 'chunk_id']]  # type: ignore

    return df_q, df_e


def validate_chunk_ids(df_questions: pd.DataFrame, vector_store: VectorStore):
    """
    Check if the chunks that are expected to appear in the context are known in the index table
    """
    known_chunks = set(vector_store.df['chunk_id'])
    expected_chunks = []
    for chunks in df_questions['expected_chunk_ids']:
        expected_chunks += (list(chunks))
    expected_chunks = set(expected_chunks)
    if '' in expected_chunks:
        expected_chunks.remove('')
    if expected_chunks - known_chunks:
        logger.error(errmsg:=f'Some chunks are in the evaluate questions\' expected chunks, but not in the index table\'s known chunks. {expected_chunks - known_chunks}')
        raise ValueError(errmsg)


def rank_all_chunks(df_questions: pd.DataFrame, vector_store: VectorStore) -> pd.DataFrame:
    """
    Takes the questions in ``df_questions`` and ranks all chunks.
    Returns a DataFrame with an exploded questions x chunks df with columns:
        [question, chunk_id, rank , score]
    """
    tmp = []
    for q in df_questions['question']:
        df_tmp = vector_store.retrieve(q, None)
        df_tmp['question'] = q
        tmp.append(df_tmp)
    df_ranks: pd.DataFrame = pd.concat(tmp, ignore_index=True)
    df_ranks = df_ranks.drop(columns=['text'])
    return df_ranks


def score_retrieval(df_expected: pd.DataFrame, df_ranks: pd.DataFrame) -> pd.DataFrame:
    df_eval = df_expected.merge(df_ranks, on=['question', 'chunk_id'], how='left')

    for k in K_VALUES:
        df_eval[f'lt_{k}'] = (df_eval['rank'] <= k)

    df = df_eval.groupby('question')[[f'lt_{k}' for k in K_VALUES]].max()
    df2 = df_eval.groupby('question')[[f'lt_{k}' for k in K_VALUES]].mean()
    df3 = df_eval.groupby('question')['rank'].min()






if __name__ == '__main__':
    set_logging('evalutate', console=False)
    # ensure chunk ids are valid
    vector_store = VectorStore.from_file()

    df_questions, df_expected = load_questions()
    validate_chunk_ids(df_questions, vector_store)
    df_ranks = rank_all_chunks(df_questions, vector_store)
    # score_questions()



