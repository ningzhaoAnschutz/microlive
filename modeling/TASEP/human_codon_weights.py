"""Human codon adaptiveness weights loaded from human_codon_weights.json.

Single source of truth: reads the full-precision JSON table at import time so
Python callers and JSON callers always agree.
"""

import json
from pathlib import Path

_WEIGHTS_JSON = Path(__file__).resolve().parent / "human_codon_weights.json"
with _WEIGHTS_JSON.open("r", encoding="utf-8") as _fh:
    HUMAN_CODON_WEIGHTS = json.load(_fh)
