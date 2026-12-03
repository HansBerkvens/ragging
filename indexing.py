from collections import defaultdict
import logging

import numpy as np
import pandas as pd
from langchain_text_splitters import MarkdownHeaderTextSplitter

from embedding import embed_documents
from config import DOCS, LOGS, INDEX, INDEX_FILE, EMBED_MODEL
from util import set_logging

START_TIME = pd.Timestamp.now()

LOG_FILE = LOGS / f"indexing_{START_TIME.strftime('%Y-%m-%d__%H%M%S')}.log"
logger = logging.getLogger('indexing')


def read_file(name: str, encoding: str = 'UTF-8') -> tuple[dict[str, str], str]:
    """
    Extracts the frontmatter and experience from a markdown file in the docs folder

    Args:
        name: name of the company or personal where the experience stands
        encoding: encoding of the markdown file, usually UTF-8

    Returns:
        frontmatter: a dict mapping source, organisation, role, period, type
        experience: a markdown string containing all experiences in this file
    """
    # check if company name is provided or file name
    if not name.endswith('.md'):
        name += '.md'

    # ensure the file exists
    if not (DOCS / name).exists():
        raise FileNotFoundError(f'File "{DOCS / name}" does not exist')

    # extract the raw text
    with open(DOCS / name, encoding=encoding) as f:
        txt = f.read()

    # drop the invisible byte-order mark that some Windows editors put at the start of a file
    txt = txt.removeprefix('\ufeff')

    # check for frontmatter
    if not txt.startswith('---'):
        raise ValueError(f'File "{name}" does not start with "---", which suggests frontmatter is missing.')

    # split text by frontmatter and experiences
    try:
        _, frontmatter_str, experiences_str = txt.split('---', maxsplit=2)
    except ValueError as err:
        raise ValueError(f'File "{name}" is missing frontmatter, please add before extracting.') from err

    # turn frontmatter into a dict
    frontmatter_dict = dict()
    for line in frontmatter_str.split('\n'):
        if not line: continue
        key, *values = line.split(':')
        frontmatter_dict[key.strip()] = ':'.join(values).strip()

    return frontmatter_dict, experiences_str


def chunkify_experiences(_str: str) -> list[dict]:
    """
    Takes an input string, which is a markdown string with experiences,
    and splits it into a separate chunk per experience.
    Each chunk is a dictionary with keys ``heading_path`` and ``text``
    """
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[('#', 'h1'), ('##', 'h2'), ('###', 'h3')],
        strip_headers=True
    )

    chunk_docs = splitter.split_text(_str)
    result = []
    for chunk in chunk_docs:
        metadata = chunk.metadata
        heading_path = [metadata.get(f'h{i}', '') for i in range(1, 4) if metadata.get(f'h{i}', '')]
        result.append({'heading_path': heading_path, 'text': chunk.page_content})
    return result


def chunkify_all_docs() -> pd.DataFrame:
    """
    Reads all experiences in the DOCS folder,
    turns individual experiences into chunks,
    concatenates all experiences into a single df.
    """
    dfs = []
    file_counts = defaultdict(int)
    for file in DOCS.glob('*.md'):
        try:
            logger.info(f'Turning "{file.name}" into chunks')
            frontmatter, experiences_str = read_file(file.name)
            chunks = chunkify_experiences(experiences_str)
            dfs.append(pd.DataFrame(chunks).assign(**frontmatter).assign(file=file.name))
            logger.info(f'Successfully turned "{file.name}" into {len(chunks)} chunks')
            file_counts['success'] += 1
        except Exception as e:
            logger.warning(f'File "{file.name}" could not be turned into chunks. Error log: {e}')
            file_counts['skipped'] += 1

    if not dfs:
        logger.error(
            errmsg := f'variable "dfs" came through as an empty list. Check the file reading and chunkification')
        raise ValueError(errmsg)

    df = pd.concat(dfs, ignore_index=True)
    df.loc[:, 'chunk_id'] = df.apply(lambda row: ' > '.join([row['file']] + row['heading_path']), axis=1)
    logger.info(f'Chunkified all documents, resulting in a df of shape {df.shape}')
    # from random import randint
    # df['chunk_id'] = [str(randint(0, 60)) for _ in range(len(df))]

    if not df['chunk_id'].is_unique:
        logger.error(
            errmsg := f'Final df with shape {df.shape} is not unique across column "chunk_id". The duplicates are {df.loc[df["chunk_id"].duplicated(keep=False), "chunk_id"].unique().tolist()}')
        raise ValueError(errmsg)

    logger.info(df['source'].value_counts())

    logger.info(
        f'Successfully chunkified {file_counts["success"]} documents ({file_counts["skipped"]} skipped) into {len(df)} chunks in {(pd.Timestamp.now() - START_TIME).seconds} seconds.')
    return df


def apply_embeddings(df: pd.DataFrame):
    df = df.copy()

    df['embed_text'] = df['chunk_id'] + '\n\n' + df['text']
    df['embedding'] = list(embed_documents(df['embed_text'].tolist()))
    embed_shape = np.vstack(df['embedding']).shape

    logger.info(f'Embedded all texts, embed shape {embed_shape}')
    return df


def save_index(df: pd.DataFrame) -> None:
    df.attrs['embed_model'] = EMBED_MODEL

    INDEX.mkdir(exist_ok=True)

    tmp_file = INDEX / 'tmp.parquet'
    df.to_parquet(tmp_file, index=False)
    df_tmp = pd.read_parquet(tmp_file)
    if df_tmp.shape != df.shape:
        logger.error(errmsg:=f'Saving the index ran into an unknown error. The saved file had shape {df_tmp.shape} instead of {df.shape}')
        raise ValueError(errmsg)

    tmp_file.replace(INDEX_FILE)
    logger.info(f'Saved new chunk for df with shape {df.shape} as {INDEX_FILE}')


if __name__ == '__main__':
    set_logging(LOG_FILE)
    df = chunkify_all_docs()
    df = apply_embeddings(df)
    save_index(df)





