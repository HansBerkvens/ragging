import logging
from functools import  partial

import pandas as pd

from util import set_logging
from config import LOGS
from generation import answer
from retrieval import VectorStore

MODULE = 'chatbot'
logger = logging.getLogger('chatbot')


if __name__ == '__main__':
    set_logging(MODULE, level=logging.WARNING)

    vector_store = VectorStore.from_file()

    _answer = partial(answer, vector_store=vector_store)

    a = _answer('Which tools do you have experience with?')
    b = _answer('What machine learning experience do you have?')
    c = _answer('How good are you in Python?')
    d = _answer('how did you travel to work?')
    e = _answer('Do you like building programs outside of work?')
    f = _answer('Tell me more about the API you made')






