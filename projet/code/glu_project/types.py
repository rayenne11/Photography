from dataclasses import dataclass

import numpy as np

@dataclass
class GLUParameters:
    a_y: np.ndarray
    a_x: np.ndarray
    b_y: np.ndarray
    b_x: np.ndarray
    w: np.ndarray
