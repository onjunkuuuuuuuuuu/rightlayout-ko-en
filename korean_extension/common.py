"""12-class extension that imports, but does not edit, RightLayout train.py."""
import importlib.util
import os
from pathlib import Path
import unicodedata

import torch

ROOT = Path(__file__).resolve().parent
TRAINER = Path(os.environ.get("RIGHTLAYOUT_TRAINER_DIR", ROOT.parent)).resolve()


def load_original(filename, module_name):
    path = TRAINER / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음. korean_extension 폴더를 CoreMLTrainer 안에 넣어주세요.")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_original("train.py", "rightlayout_original_train")
CLASSES = list(base.CLASSES) + ["ko", "ko_from_en", "en_from_ko"]
INPUT_LENGTH = 64
JAMO = "".join(chr(n) for n in range(0x1100, 0x1113))
JAMO += "".join(chr(n) for n in range(0x1161, 0x1176))
JAMO += "".join(chr(n) for n in range(0x11A8, 0x11C3))
JAMO += "".join(chr(n) for n in range(0x3131, 0x3164))
ALPHABET = "".join(dict.fromkeys(base.ALPHABET + JAMO))
CHAR_TO_IDX = {char: i + 1 for i, char in enumerate(ALPHABET)}
UNK_IDX = len(CHAR_TO_IDX) + 1
VERSION = "rightlayout-ko-v1"


def tokenize(text):
    # Training and prediction share this exact normalization.
    return [CHAR_TO_IDX.get(char, UNK_IDX) for char in unicodedata.normalize("NFD", str(text))]


def encode(text):
    ids = tokenize(text)[:INPUT_LENGTH] or [UNK_IDX]
    return ids + [0] * (INPUT_LENGTH - len(ids))


class KoreanTransformer(base.LayoutTransformer):
    def __init__(self):
        # These changes exist only in the imported module in this process.
        base.INPUT_LENGTH = INPUT_LENGTH
        base.VOCAB_SIZE = UNK_IDX + 1
        base.CLASSES = CLASSES
        super().__init__()
        self.transformer.enable_nested_tensor = False
        self.transformer.use_nested_tensor = False

    def forward(self, ids):
        valid = ids.ne(0)
        x = self.pos_encoder(self.embedding(ids))
        x = self.transformer(x, src_key_padding_mask=~valid)
        mask = valid.unsqueeze(-1).to(x.dtype)
        x = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.fc2(self.gelu(self.fc1(self.dropout(x))))


def check_metadata(checkpoint):
    if checkpoint.get("version") != VERSION or checkpoint.get("classes") != CLASSES:
        raise ValueError("한국어 확장 모델 파일이 아닙니다. train_ko.py로 새 모델을 학습해주세요.")
    if checkpoint.get("alphabet") != ALPHABET or checkpoint.get("input_length") != INPUT_LENGTH:
        raise ValueError("학습 때의 문자 목록/길이가 현재 파일과 다릅니다.")
