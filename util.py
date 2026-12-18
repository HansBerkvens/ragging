import logging
import sys

import pandas as pd
import numpy as np

from config import LOGS


def coerce_list(x):
    if isinstance(x, list) and len(x) == 1 and x[0] == '':
        return []

    if isinstance(x, (str, int, float, list)) and (not x):
        return []

    if isinstance(x, str):
        return [x]

    if isinstance(x, np.ndarray):
        return list(x)

    print('coerce list not applied for ', type(x), 'with value', x)
    return list(x)


def set_logging(module_name, console: bool = True, level:int = logging.INFO):
    file = LOGS / f"{module_name}_{pd.Timestamp.now().strftime('%Y-%m-%d__%H%M%S')}.log"
    LOGS.mkdir(exist_ok=True)
    handlers = [logging.FileHandler(file, mode='w', encoding='utf-8')]
    if console:
        handlers += [logging.StreamHandler(sys.stdout)]

    logging.basicConfig(
        level=level,
        format='%(asctime)s\t\t%(levelname)s %(name)s: %(message)s',
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )

