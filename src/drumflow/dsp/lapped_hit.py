"""Reversible mono time-frequency coordinates with explicit local power and signed bass."""

import numpy as np
from drumflow import RATE

HOP = 128
T = 256
N = HOP * T
HALF = HOP // 2
LOW = 8
CUTS = np.array([0, 1, 2, 4, 8, 12, 16, 24, 32, 46, 64, 84, 96, 112, 128], int)
COUNTS = np.diff(CUTS)
BANDS = len(COUNTS)
OWNER = np.repeat(np.arange(BANDS), COUNTS)
SMOOTH = (7, 5, 3, 3)
FLOOR = 1.0e-5
CELLS = 8
BODY = LOW + BANDS + CELLS
DETAIL = HOP - LOW
FADE = 1024
STEP_MS = HOP * 1000 / RATE
VERSION = "mono-lapped-128-v1"


def gains(db):
    return 10.0 ** (np.clip(db, -100.0, 70.0) * 0.05)
