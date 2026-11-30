import random

import numpy as np
import torch
from torch.backends import cudnn


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def count_parameters_in_M(model):
    return sum(p.numel() for p in model.parameters()) / 1e6
