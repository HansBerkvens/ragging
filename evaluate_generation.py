import pandas as pd
import numpy as np
import logging
import argparse
import requests
import json
import hashlib


from retrieval import VectorStore
from config import EVAL, QUESTIONS_FILE, ANSWERS_FILE, VERDICTS_FILE, CHAT_MODEL, MODEL_TEMPERATURE, EMBED_MODEL, \
    K_PROMPT
from embedding import ask_llm
from generation import build_prompt, PROMPT_HASH, SYSTEM_PROMPT
from questions import load_questions, validate_chunk_ids
from util import set_logging


START_TIME = pd.Timestamp.now()

logger = logging.getLogger('evaluate_generation')


def make_prompt_id(prompt: str):
    key = f'{CHAT_MODEL}|{MODEL_TEMPERATURE}|{SYSTEM_PROMPT}|{prompt}'
    return hashlib.md5(key.encode()).hexdigest()


def build_prompts(df_questions: pd.DataFrame, vector_store: VectorStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """

    Args:
        df_questions: from load_questions
        vector_store: VectoreStore object that can retrieve k chunks per question

    Returns:
        df_prompts: pd.DataFrame with columns ['question', 'prompt' and 'prompt_id']
        df_context: pd.DataFrame with columns ['question', 'chunk_id']
    """
    prompts = []
    context = []
    for q in df_questions['question']:
        df_retrieved = vector_store.retrieve(q)
        prompt = build_prompt(q, df_retrieved)
        prompt_id = make_prompt_id(prompt)
        prompts.append({"question": q, "prompt": prompt, "prompt_id": prompt_id})
        context += [(q, chunk_id) for chunk_id in df_retrieved["chunk_id"]]

    return pd.DataFrame(prompts), pd.DataFrame(context, columns=["question", "chunk_id"])


def answer_prompts(df_prompts) -> pd.DataFrame:
    """

    Args:
        df_prompts: pd.DataFrame with columns ['question', 'prompt' and 'prompt_id']

    Returns:
        df_answers: pd.DataFrame with columns ['question', 'prompt_id', 'response']
    """
    known_answers = dict()
    if ANSWERS_FILE.exists():
        with ANSWERS_FILE.open(encoding='utf-8') as f:
            known_answers = {json.loads(line)["prompt_id"]: json.loads(line)["response"] for line in f if line.strip()}

    results = []
    with ANSWERS_FILE.open('a', encoding='utf-8') as f:
        for row in df_prompts.itertuples(index=False):
            if row.prompt_id not in known_answers:
                try:
                    response = ask_llm(row.prompt, SYSTEM_PROMPT)
                except requests.exceptions.Timeout:
                    continue
                f.write(json.dumps({"question": row.question, "response": response, "prompt_id": row.prompt_id}, ensure_ascii=False) + "\n")
                f.flush()
            else:
                response = known_answers[row.prompt_id]

            results.append({"question": row.question, "prompt_id": row.prompt_id, "response": response})
    return pd.DataFrame(results)


def judge_answers(df_answers: pd.DataFrame) -> pd.DataFrame:
    """

    Args:
        df_answers: pd.DataFrame with columns ['question', 'prompt_id', 'response']

    Returns:
        df_verdicts: pd.DataFrame with columns ['question', 'response', 'verdict']
    """
    responses = {'c', 'p', 'w', 'i'}

    known_verdicts  = dict()
    if VERDICTS_FILE.exists():
        with VERDICTS_FILE.open(encoding='utf-8') as f:
            known_verdicts = {(json.loads(line)["question"], json.loads(line)["response"]): json.loads(line)["verdict"] for line in f if line.strip()}

    n = len(df_answers)
    result = []
    with VERDICTS_FILE.open("a", encoding='utf-8') as f:
        for row in df_answers.itertuples(index=True):
            idx = row.Index
            question = row.question
            response = row.response
            if (question, response) in known_verdicts:
                verdict = known_verdicts[(question, response)]
            else:
                verdict = None
                while verdict is None or verdict not in responses:
                    verdict = input(f'({idx+1}/{n})\nQuestion:\n{question}\n\nResponse:\n{response}\n\nPlease type your verdict c (correct), p (partial), w (wrong), i (invented).')

                f.write(json.dumps({"question": question, "response": response, "verdict": verdict}, ensure_ascii=False) + "\n")
                f.flush()

            result.append({"question": question, "response": response, "verdict": verdict})

    return pd.DataFrame(result)


def create_results(
    df_questions: pd.DataFrame,
    df_expected: pd.DataFrame,
    df_context: pd.DataFrame,
    df_answers: pd.DataFrame,
    df_verdicts: pd.DataFrame
) -> pd.DataFrame:
    df_hits = df_expected.merge(df_context, on=['question', 'chunk_id'], how='inner')

    df = df_questions[['question', 'type', 'origin']].copy()
    df['context_hit'] = df['question'].isin(df_hits['question']).astype('boolean')
    df.loc[df['type'] == 'unanswerable', 'context_hit'] = pd.NA

    df = df.merge(df_answers, how='left', on='question')
    df = df.merge(df_verdicts[['question', 'verdict']], how='left', on='question')

    response = df['response'].str.replace('’', "'")
    df['declined'] = response.str.contains("don't know|do not know|rather not speculate", case=False).astype('boolean')

    df.loc[df['response'].isna(), 'declined'] = pd.NA

    df['run_at'] = START_TIME
    df['chat_model'] = CHAT_MODEL
    df['embed_model'] = EMBED_MODEL
    df['temperature'] = MODEL_TEMPERATURE
    df['k_prompt'] = K_PROMPT
    df['prompt_hash'] = PROMPT_HASH

    return df


if __name__ == '__main__':

    set_logging('evaluate_generation')
    vector_store = VectorStore.from_file()

    df_questions, df_expected = load_questions()
    validate_chunk_ids(df_questions, set(vector_store.df['chunk_id']))

    df_prompts, df_context = build_prompts(df_questions, vector_store)

    df_answers = answer_prompts(df_prompts)
    df_verdicts = judge_answers(df_answers)
    df_results = create_results(df_questions, df_expected, df_context, df_answers, df_verdicts)

    results_dir = EVAL / 'results'
    results_dir.mkdir(exist_ok=True)
    df_results.to_parquet(results_dir / f'generation_{START_TIME.strftime("%Y-%m-%d__%H%M%S")}.parquet', index=False)

    df_cross = pd.crosstab(df_results['context_hit'], df_results['verdict'])
    logger.info('\n' + df_cross.to_string())
    df_unanswerable = df_results.loc[df_results['type'] == 'unanswerable', ['question', 'declined', 'verdict']]
    logger.info('\n' + df_unanswerable.to_string())




