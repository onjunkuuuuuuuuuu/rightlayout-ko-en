"""Reuse the previous fixed feature extractor and model architecture."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
CONTEXT_ROOT=Path(os.environ.get("RIGHTLAYOUT_CONTEXT_DIR",ROOT.parent/"korean_context")).resolve()
if not (CONTEXT_ROOT/"shared.py").exists():
    raise FileNotFoundError("korean_round2와 korean_context 폴더를 CoreMLTrainer 안에 나란히 두세요.")
sys.path.insert(0,str(CONTEXT_ROOT))
