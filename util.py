import logging
import sys

import numpy as np

from config import LOGS


def coerce_list(x):
    if isinstance(x, (str, int, float, list)) and (not x):
        return []

    if isinstance(x, str):
        return [x]

    if isinstance(x, np.ndarray):
        return list(x)

    print('coerce list not applied for ', type(x))
    return list(x)


def set_logging(file_name, console: bool = True, level:int = logging.INFO):
    LOGS.mkdir(exist_ok=True)
    if console:
        logging.basicConfig(
            level=level,
            format='%(asctime)s\t\t%(levelname)s %(name)s: %(message)s',
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.FileHandler(file_name, mode='w', encoding='utf-8'),
                logging.StreamHandler(sys.stdout),
            ],
            force=True,
        )
    else:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s\t\t%(levelname)s %(name)s: %(message)s',
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.FileHandler(file_name, mode='w', encoding='utf-8'),
            ],
            force=True,
        )

