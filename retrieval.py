from pathlib import Path
import logging
from dataclasses import dataclass, field
from typing import Self

import numpy as np
import pandas as pd

from config import INDEX_FILE, EMBED_MODEL, K_PROMPT
from util import coerce_list
from embedding import embed_query

logger = logging.getLogger('retrieval')


@dataclass
class VectorStore:
    df: pd.DataFrame
    matrix: np.ndarray = field(init=False, repr=False)
    dict_row_chunkId: dict[int, str] = field(init=False, repr=False)
    dict_row_chunkId_inv: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self):
        self.matrix = np.vstack(self.df['embedding'])
        self.dict_row_chunkId = dict(zip(self.df.index, self.df['chunk_id']))
        self.dict_row_chunkId_inv = dict(zip(self.df['chunk_id'], self.df.index))

    def __repr__(self) -> str:
        return f'VectorStore object with chunks in a df of shape {self.df.shape}'

    def __len__(self):
        return len(self.df)

    @classmethod
    def from_file(cls, path: Path = INDEX_FILE) -> Self:
        """
            Takes the ``path`` and loads the chunks from it.
            Returns the VectorStore object.

            Returns:
                VectorStore object with df: pd.DataFrame with 1 row per known chunk and columns
                        ['heading_path', 'text', 'source', 'organisation', 'role', 'period',
                        'type', 'file', 'chunk_id', 'embed_text', 'embedding']
            """
        df = pd.read_parquet(path)
        df['embedding'] = df['embedding'].apply(coerce_list)
        df['heading_path'] = df['heading_path'].apply(coerce_list)

        if df.attrs['embed_model'] != EMBED_MODEL:
            raise ValueError(
                f'Embed model ({EMBED_MODEL}) and model from saved index ({df.attrs['embed_model']}) do not match')
        return cls(df)


    def retrieve(self, question: str, k: int | None = K_PROMPT) -> pd.DataFrame:
        """
            embeds the ``question`` to an embedding vector,
            compares to the chunks in ``self.df``,
            and returns the ``k`` nearest chunks

            Args:
                question: A question a user might ask
                k: number of nearest chunks to the question to retrieve or ``None``
                    If set to ``None``, all chunks will be returned

            Returns:
                df: pd.DataFrame with the ``k`` chunks most similar to the question with columns
                        ['chunk_id', 'text', 'score', 'rank']
        """
        logger.info(f'Question: {question}')
        k = k if k is not None else len(self)
        q = embed_query(question)
        scores = pd.Series(self.matrix @ q)
        scores = scores.sort_values(ascending=False)
        rows = list(scores.index)[:k]
        df_result: pd.DataFrame = self.df.loc[rows, ['chunk_id', 'text']].reset_index(drop=True).copy()
        df_result['score'] = scores.loc[rows].tolist()
        df_result['rank'] = [i for i in range(1, 1 + len(df_result))]
        logger.info(
            f'Retrieved chunks: {"\n---\n".join((df_result['chunk_id'] + ' (score: ' + df_result['score'].round(2).astype('str') + ')' + '\n' + df_result['text']))}')
        return df_result



if __name__ == '__main__':
    tmp2 = VectorStore.from_file()
