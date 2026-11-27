"""Interactive preview; a new experimental model does not replace the deployed model."""
import argparse
import json

from semantic import (ROOT, VERSION, FEATURE_DIM, SemanticFeatures, FrozenFeatures,
                      DecisionHead, feature_tensor, torch)
from predict_context import PROTECTED
from shared import TARGET_RE
from layout import en_to_ko


class SemanticCorrector:
    def __init__(self, path=None):
        self.path = path or ROOT / "models/semantic.pt"
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        assert checkpoint["version"] == VERSION and checkpoint["feature_dim"] == FEATURE_DIM
        self.words = FrozenFeatures()
        assert checkpoint["base_hash"] == self.words.sha256
        manifest = json.loads((ROOT / "pretrained_manifest.json").read_text())
        assert checkpoint["pretrained_revision"] == manifest["revision"]
        self.semantic = SemanticFeatures() if checkpoint["use_semantic"] else None
        self.model = DecisionHead().eval()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.threshold = checkpoint["threshold"]
        self.use_semantic = checkpoint["use_semantic"]

    @torch.inference_mode()
    def correct(self, sentence):
        protected = [m.span() for m in PROTECTED.finditer(sentence)]
        matches = [m for m in TARGET_RE.finditer(sentence) if 2 <= len(m.group()) <= 30
                   and not any(m.start() < end and start < m.end() for start, end in protected)]
        rows = [dict(sentence=sentence, target_start=m.start(), target_end=m.end(), target=m.group()) for m in matches]
        if not rows:
            return sentence, []
        self.words.prepare([row["target"] for row in rows])
        if self.use_semantic:
            self.semantic.prepare(rows, log=lambda _: None)
        features = feature_tensor(rows, self.words, self.semantic, self.use_semantic)
        scores = self.model(features).softmax(-1)[:, 1].tolist()
        details = []
        for row, score in zip(rows, scores):
            change = score >= self.threshold
            candidate = en_to_ko(row["target"])
            details.append(dict(start=row["target_start"], end=row["target_end"], target=row["target"],
                                candidate=candidate, changed=change, score=score,
                                output=candidate if change else row["target"]))
        result = sentence
        for item in reversed(details):
            result = result[:item["start"]] + item["output"] + result[item["end"]:]
        return result, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = SemanticCorrector(ROOT / "models" / ("word_control.pt" if args.control else "semantic.pt"))
    print("한국어 문맥 추가 실험 | 입력 문장과 교정 제안을 비교하세요. 종료: exit")
    print("교정 점수는 정답일 확률로 보정된 신뢰도가 아닙니다.")
    try:
        while True:
            text = input("\n입력: ")
            if text.strip().lower() == "exit":
                break
            if not text.strip():
                continue
            output, details = model.correct(text)
            print("원문:", text)
            print("교정 제안:", output)
            for item in details:
                if item["changed"]:
                    print(f"  {item['target']} → {item['output']} | 교정 점수 {item['score']:.1%}")
    except (EOFError, KeyboardInterrupt):
        print("\n테스트 종료")


if __name__ == "__main__":
    main()
