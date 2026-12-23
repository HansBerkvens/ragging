import pandas as pd
import numpy as np
import logging
import argparse

from retrieval import VectorStore
from config import EVAL, INDEX_FILE, QUESTIONS_FILE
from generation import answer
from embedding import EMBED_MODEL
from util import coerce_list, set_logging

K_VALUES = [1, 3, 5]
START_TIME = pd.Timestamp.now()

logger = logging.getLogger('evaluate_retrieval')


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

    df_e: pd.DataFrame = df_q.loc[df_q['expected_chunk_ids'].apply(len) > 0]  # type: ignore
    df_e = df_e.rename(columns={'expected_chunk_ids': 'chunk_id'}).explode('chunk_id')[['question', 'chunk_id']]  # type: ignore

    return df_q, df_e


def validate_chunk_ids(df_questions: pd.DataFrame, known_chunk_ids: set):
    """
    Check if the chunks that are expected to appear in the context are known in the index table
    """
    expected_chunks = []
    for chunks in df_questions['expected_chunk_ids']:
        expected_chunks += (list(chunks))
    expected_chunks = set(expected_chunks)
    if '' in expected_chunks:
        expected_chunks.remove('')
    if expected_chunks - known_chunk_ids:
        logger.error(errmsg:=f'Some chunks are in the evaluate questions\' expected chunks, but not in the index table\'s known chunks. {expected_chunks - known_chunk_ids}')
        raise ValueError(errmsg)