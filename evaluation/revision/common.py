import math

import numpy as np


def qhat(s, a=0.1):
    return np.sort(s)[min(len(s), math.ceil((len(s) + 1) * (1 - a))) - 1]


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
