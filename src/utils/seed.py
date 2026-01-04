import random

import numpy as np
import torch


def set_random_seed(seed: int = 2025):
    """
    numpy, torch, random 모듈의 시드를 동시에 고정하는 함수

    Args:
        seed (int): 고정할 시드 값
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
