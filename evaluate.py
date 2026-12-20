import pandas as pd
import numpy as np
import logging

from retrieval import VectorStore
from config import EVAL, INDEX_FILE
from embedding import EMBED_MODEL
from util import coerce_list, set_logging

QUESTIONS_FILE = EVAL / 'questions.csv'
K_VALUES = [1, 3, 5]
START_TIME = pd.Timestamp.now()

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
    df_ranks = df_ranks.set_index('question')
    df_ranks['top_score'] = df_ranks.groupby('question')['score'].max()
    df_ranks = df_ranks.reset_index()
    return df_ranks


def score_retrieval(df_expected: pd.DataFrame, df_ranks: pd.DataFrame) -> pd.DataFrame:
    df_eval = df_expected.merge(df_ranks, on=['question', 'chunk_id'], how='left')


    for k in K_VALUES:
        df_eval[f'in_top_{k}'] = (df_eval['rank'] <= k)

    df1 = df_eval.groupby('question')[[f'in_top_{k}' for k in K_VALUES]].max()  # type: ignore
    df1.columns = [f'hit_at_{k}' for k in K_VALUES]
    df3 = df_eval.groupby('question')['rank'].min()
    df3.name = 'first_rank'
    df4 = df_eval.groupby('question').size()
    df4.name = 'n_expected'
    df5 = df_eval.groupby('question')[[f'in_top_{k}' for k in K_VALUES]].sum()  # type: ignore
    for k in K_VALUES:
        df5[f'recall_at_{k}'] = df5[f'in_top_{k}'] / df4.clip(upper=k).values
    df5 = df5.loc[:, [f'recall_at_{k}' for k in K_VALUES]]

    df = pd.concat([df1, df3, df4, df5], axis=1).reset_index()
    for k in K_VALUES:
        df[f'hit_at_{k}'] = df[f'hit_at_{k}'].astype('boolean')
    df['first_rank'] = df['first_rank'].astype('Int64')
    df['n_expected'] = df['n_expected'].astype('Int64')
    return df


def check_final_validity(df: pd.DataFrame):
    """
    Runs checks on df_results to ensure the scores are valid
    """
    df_answerable = df[df['type'] != 'unanswerable']
    for k1, k2 in zip(K_VALUES[:-1], K_VALUES[1:]):
        violations = df_answerable[f'hit_at_{k1}'] > df_answerable[f'hit_at_{k2}']
        if any(violations):
            violation_qs = df_answerable.loc[violations]['question'].to_list()
            raise ValueError(
                f'The following questions register a hit at "hit_at_{k1}", but no hit at "hit_at_{k2}; which is logically impossible: {violation_qs}')


def print_summary(df: pd.DataFrame):
    """
    Takes df_results and prints summary statistics for the retrieved chunks
    df with columns: ['question', 'type', 'origin', 'hit_at_1', 'hit_at_3', 'hit_at_5',
       'first_rank', 'n_expected', 'recall_at_1', 'recall_at_3', 'recall_at_5',
       'top_score', 'run_at', 'embed_model', 'n_chunks', 'index_modified_at']
    """
    df = df.copy()
    df_answerable = df[df['type'] != 'unanswerable']
    cols = {f'hit_at_{k}': 'mean' for k in K_VALUES}
    cols.update({f'recall_at_{k}': 'mean' for k in K_VALUES})
    cols.update({'question': 'count'})
    logger.info('Hit and recall\n' + df_answerable.groupby(['origin', 'type']).agg(cols).to_string())  # type: ignore

    df_scores = df.groupby(['origin', 'type']).agg({
        'first_rank': ['min', 'max', 'mean', 'median'],
        'top_score': ['min', 'max', 'mean', 'median'],
        'question': 'count',
    })
    logger.info('First rank and top scores\n' + df_scores.to_string())

    df_misses = df.loc[df[f'hit_at_{max(K_VALUES)}'] == False][['origin', 'question', 'first_rank']]
    logger.info('Questions whos answer did not land in the top chunks\n' + df_misses.to_string())



if __name__ == '__main__':
    set_logging('evaluate', console=True)
    # ensure chunk ids are valid
    vector_store = VectorStore.from_file()

    df_questions, df_expected = load_questions()
    validate_chunk_ids(df_questions, vector_store)
    df_ranks = rank_all_chunks(df_questions, vector_store)
    df_retrieval = score_retrieval(df_expected, df_ranks)
    q_to_top_score = dict(zip(df_ranks['question'], df_ranks['top_score']))

    logging.info(f'{df_questions.shape = }')
    df_results = df_questions[['question', 'type', 'origin']].merge(df_retrieval, on='question', how='left')
    df_results['top_score'] = df_results['question'].map(q_to_top_score)
    df_results['run_at'] = START_TIME.strftime("%Y-%m-%d %H:%M:%S")
    df_results['embed_model'] = EMBED_MODEL
    df_results['n_chunks'] = len(vector_store)
    df_results['index_modified_at'] = pd.to_datetime(INDEX_FILE.stat().st_mtime, unit='s').strftime("%Y-%m-%d %H:%M:%S")
    logging.info(f'{df_results.shape = }')

    check_final_validity(df_results)
    print_summary(df_results)

    results_dir = EVAL / 'results'
    results_dir.mkdir(exist_ok=True)
    df_results.to_parquet(results_dir / f'retrieval_{START_TIME.strftime('%Y-%m-%d__%H%M%S')}.parquet', index=False)







