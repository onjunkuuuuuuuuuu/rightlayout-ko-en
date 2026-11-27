"""Shared preprocessing, frozen v1 features, and comparable token/context heads."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
V1_DIR = Path(os.environ.get("RIGHTLAYOUT_V1_DIR", ROOT.parent / "korean_extension")).resolve()
sys.path.insert(0, str(V1_DIR))
from common import ALPHABET, CHAR_TO_IDX, UNK_IDX, INPUT_LENGTH, KoreanTransformer, encode, check_metadata
from layout import en_to_ko

VERSION = "rightlayout-context-v1"
WORD_DIM = 288
CONTEXT_SIDE = 80
CONTEXT_LENGTH = CONTEXT_SIDE * 2 + 1
SEP_IDX = UNK_IDX + 1
VOCAB_SIZE = SEP_IDX + 1
TARGET_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized(text):
    return unicodedata.normalize("NFD", text)


def context_ids(sentence, start, end):
    left = normalized(sentence[:start])[-CONTEXT_SIDE:]
    right = normalized(sentence[end:])[:CONTEXT_SIDE]
    ids = [CHAR_TO_IDX.get(c, UNK_IDX) for c in left]
    ids += [SEP_IDX] + [CHAR_TO_IDX.get(c, UNK_IDX) for c in right]
    return ids + [0] * (CONTEXT_LENGTH - len(ids))


def model_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FrozenFeatures:
    def __init__(self, path=None):
        self.path = Path(path or V1_DIR / "model_ko.pth")
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        check_metadata(checkpoint)
        self.model = KoreanTransformer().eval()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.requires_grad_(False)
        self.words = set(checkpoint["english_words"])
        self.sha256 = model_hash(self.path)
        self.cache = {}

    @torch.inference_mode()
    def vectors(self, strings, batch_size=128):
        pooled, scores = [], []
        for offset in range(0, len(strings), batch_size):
            ids = torch.tensor([encode(s) for s in strings[offset:offset+batch_size]], dtype=torch.long)
            valid = ids.ne(0)
            x = self.model.pos_encoder(self.model.embedding(ids))
            x = self.model.transformer(x, src_key_padding_mask=~valid)
            mask = valid.unsqueeze(-1).to(x.dtype)
            x = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            logits = self.model.fc2(self.model.gelu(self.model.fc1(x)))
            pooled.append(x)
            scores.append(logits.softmax(-1))
        return torch.cat(pooled), torch.cat(scores)

    def prepare(self, tokens):
        missing = sorted(set(tokens) - self.cache.keys())
        if not missing:
            return
        original, original_scores = self.vectors(missing)
        decoded_strings = [en_to_ko(t) for t in missing]
        decoded, decoded_scores = self.vectors(decoded_strings)
        for i, (token, candidate) in enumerate(zip(missing, decoded_strings)):
            stats = torch.tensor([
                min(len(token), 30)/30, min(len(candidate), 30)/30,
                sum('가' <= c <= '힣' for c in candidate)/max(1,len(candidate)),
                sum('ㄱ' <= c <= 'ㅣ' for c in candidate)/max(1,len(candidate)),
                float(token.lower() in self.words), float(token[:1].isupper()),
                float(token.isupper()), float("'" in token),
            ])
            self.cache[token] = torch.cat((original[i], original_scores[i], decoded[i], decoded_scores[i], stats)).clone()
        assert next(iter(self.cache.values())).numel() == WORD_DIM

    def get(self, token):
        self.prepare([token])
        return self.cache[token]


class DecisionModel(nn.Module):
    """Same target features and head for both experiments; optional surrounding text."""
    def __init__(self, use_context):
        super().__init__()
        self.use_context = bool(use_context)
        if self.use_context:
            self.embedding = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(32, 32, k, padding=k//2) for k in (3,5,7)])
            self.context_projection = nn.Sequential(nn.Linear(192,96), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(WORD_DIM + (96 if use_context else 0)),
                                  nn.Linear(WORD_DIM + (96 if use_context else 0),128),
                                  nn.GELU(),nn.Dropout(.2),nn.Linear(128,2))

    def forward(self, word_features, context):
        if not self.use_context:
            return self.head(word_features)
        valid = context.ne(0)
        x = self.embedding(context).transpose(1,2)
        pooled = []
        for conv in self.convs:
            y = torch.nn.functional.gelu(conv(x))
            mask = valid.unsqueeze(1)
            maximum = y.masked_fill(~mask, -1e4).amax(-1)
            mean = (y * mask).sum(-1) / mask.sum(-1).clamp_min(1)
            pooled.extend((maximum,mean))
        context_features = self.context_projection(torch.cat(pooled,-1))
        return self.head(torch.cat((word_features,context_features),-1))


def metrics(rows, probabilities, threshold):
    y = [int(r["label"]) for r in rows]
    pred = [float(p) >= threshold for p in probabilities]
    tp = sum(a and b for a,b in zip(y,pred))
    tn = sum(not a and not b for a,b in zip(y,pred))
    fp = sum(not a and b for a,b in zip(y,pred))
    fn = sum(a and not b for a,b in zip(y,pred))
    positives=sum(y)
    return {"n":len(rows),"positives":positives,"negatives":len(y)-positives,
            "accuracy":(tp+tn)/max(1,len(y)),"precision":tp/max(1,tp+fp),
            "recall":tp/max(1,tp+fn) if positives else None,"f1":2*tp/max(1,2*tp+fp+fn) if positives else None,
            "normal_english_false_correction_rate":fp/max(1,fp+tn),
            "tp":tp,"tn":tn,"fp":fp,"fn":fn,"threshold":threshold}


def choose_threshold(rows, probabilities, max_fpr=.01):
    # Uses validation ONLY. 1.000001 means abstain if no positive decision qualifies.
    choices = sorted(set([.5,1.000001] + [float(p)+1e-7 for p in probabilities]))
    feasible = [metrics(rows,probabilities,t) for t in choices]
    feasible = [m for m in feasible if m["normal_english_false_correction_rate"] <= max_fpr]
    return max(feasible,key=lambda m:(m["f1"],-m["normal_english_false_correction_rate"],m["threshold"]))
