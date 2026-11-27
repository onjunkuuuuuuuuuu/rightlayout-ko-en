"""Frozen Korean pretrained contextual features plus the existing word features."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime"))
sys.path.insert(0, str(ROOT.parent / "korean_context"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from torch import nn
from transformers import ElectraConfig, ElectraForPreTraining, ElectraTokenizerFast
from shared import FrozenFeatures, load_rows, metrics
from layout import en_to_ko

VERSION = "rightlayout-semantic-v1"
SEMANTIC_DIM = 1283
FEATURE_DIM = 288 + SEMANTIC_DIM


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    return hashlib.sha256(json.dumps([row["sentence"], row["target_start"], row["target_end"]],
                                    ensure_ascii=False).encode()).hexdigest()


def window_pair(row):
    sentence, start, end = row["sentence"], row["target_start"], row["target_end"]
    target = sentence[start:end]
    assert target == row["target"]
    left = unicodedata.normalize("NFC", sentence[max(0, start-48):start])
    right = unicodedata.normalize("NFC", sentence[end:end+48])
    candidate = en_to_ko(target)
    return [(left + word + right, len(left), len(left) + len(word)) for word in (target, candidate)]


class SemanticFeatures:
    def __init__(self):
        self.manifest = json.loads((ROOT / "pretrained_manifest.json").read_text())
        for record in self.manifest["files"]:
            assert sha(ROOT / "pretrained" / record["file"]) == record["sha256"]
        self.tokenizer = ElectraTokenizerFast.from_pretrained(ROOT / "pretrained", local_files_only=True)
        config = ElectraConfig.from_pretrained(ROOT / "pretrained", local_files_only=True)
        self.model = ElectraForPreTraining(config)
        state = torch.load(ROOT / "pretrained/pytorch_model.bin", map_location="cpu", weights_only=True)
        # Older Transformers serialized this deterministic, non-trainable buffer.
        # Validate it before removing it; all learned weights still load strictly.
        position_ids = state.pop("electra.embeddings.position_ids", None)
        if position_ids is not None:
            assert torch.equal(position_ids, torch.arange(config.max_position_embeddings).unsqueeze(0))
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)
        self.cache = {}
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def encode_pairs(self, rows):
        pairs = [pair for row in rows for pair in window_pair(row)]
        inputs = self.tokenizer([p[0] for p in pairs], return_offsets_mapping=True,
                                return_tensors="pt", padding=True, truncation=True, max_length=128)
        offsets = inputs.pop("offset_mapping")
        target_mask = torch.stack([(offsets[i, :, 0] < end) & (offsets[i, :, 1] > start)
                                   for i, (_, start, end) in enumerate(pairs)])
        assert bool(target_mask.any(-1).all()), "Target lost during tokenization"
        hidden = self.model.electra(**inputs).last_hidden_state
        logits = self.model.discriminator_predictions(hidden)
        # Padding and special tokens are excluded from both pools.
        sentence_mask = inputs["attention_mask"].bool() & offsets[:, :, 1].gt(offsets[:, :, 0])
        def pool(values, mask):
            return (values * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        target_vectors = pool(hidden, target_mask)
        sentence_vectors = pool(hidden, sentence_mask)
        target_logits = (logits * target_mask).sum(-1) / target_mask.sum(-1)
        original, candidate = target_vectors[::2], target_vectors[1::2]
        score_original, score_candidate = target_logits[::2], target_logits[1::2]
        vectors = torch.cat((original, candidate, candidate-original,
                             sentence_vectors[::2], sentence_vectors[1::2],
                             torch.stack((score_original, score_candidate, score_candidate-score_original), -1)), -1)
        assert vectors.shape == (len(rows), SEMANTIC_DIM)
        return vectors

    def prepare(self, rows, log=print, batch_size=32):
        missing = list({key(row): row for row in rows if key(row) not in self.cache}.values())
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start+batch_size]
            vectors = self.encode_pairs(batch)
            for row, vector in zip(batch, vectors):
                self.cache[key(row)] = vector.to(torch.float16).clone()
            if start == 0 or (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(missing):
                log(f"semantic feature pairs {min(start+batch_size,len(missing))}/{len(missing)}")


class DecisionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(FEATURE_DIM), nn.Linear(FEATURE_DIM, 128),
                                     nn.GELU(), nn.Dropout(.2), nn.Linear(128, 2))

    def forward(self, features):
        return self.network(features)


def feature_tensor(rows, words, semantic, use_semantic):
    word_tensor = torch.stack([words.get(row["target"]) for row in rows])
    if use_semantic:
        contexts = torch.stack([semantic.cache[key(row)].float() for row in rows])
    else:
        contexts = torch.zeros(len(rows), SEMANTIC_DIM)
    return torch.cat((word_tensor, contexts), -1)
