"""Meaningful offline checks; no writes to the original RightLayout folder."""
import torch

from common import CLASSES, UNK_IDX, INPUT_LENGTH, KoreanTransformer, encode, tokenize
from layout import en_to_ko, ko_to_en
from predict_ko import correct_token


def main():
    cases = {"dkssud": "안녕", "dkssudgktpdy": "안녕하세요", "rhkwp": "과제",
             "rkqt": "값", "go": "해", "Rk": "까", "hello": "ㅗ디ㅣㅐ"}
    for keys, korean in cases.items():
        assert en_to_ko(keys) == korean, (keys, en_to_ko(keys), korean)
        assert ko_to_en(korean) == keys, (korean, ko_to_en(korean), keys)
    for n in range(0xAC00, 0xD7A4):
        korean = chr(n)
        assert en_to_ko(ko_to_en(korean)) == korean, korean
    assert ko_to_en("ㄻㄳ") == "fart"
    assert encode("안녕") != encode("오늘")
    assert encode("안녕") == encode("안녕")
    assert UNK_IDX not in tokenize("안녕 ㄳ ㅗ디ㅣㅐ")
    assert encode("🙂")[0] == UNK_IDX and UNK_IDX != 0
    torch.set_num_threads(2)
    model = KoreanTransformer().eval()
    x = torch.tensor([encode("안녕"), encode("dkssud"), encode("")])
    with torch.inference_mode():
        logits = model(x)
    assert logits.shape == (3, 12) and torch.isfinite(logits).all()
    # Padding must not affect valid-character outputs at inference.
    with torch.inference_mode():
        baseline = model(x[:1])
        model.embedding.weight[0].fill_(100)
        changed_pad = model(x[:1])
    assert torch.allclose(baseline, changed_pad, atol=1e-5)
    model.train()
    torch.nn.functional.cross_entropy(model(x), torch.tensor([9, 10, 1])).backward()
    assert model.embedding.weight.grad[0].abs().sum().item() == 0

    class FixedPrediction:
        def __init__(self, label, score=20):
            self.label, self.score = label, score
        def __call__(self, x):
            logits = torch.zeros((len(x), len(CLASSES)))
            logits[:, CLASSES.index(self.label)] = self.score
            return logits

    high = FixedPrediction("ko_from_en")
    assert correct_token("dkssud", high, {"hello", "go"}, .85, .2)[0] == "안녕"
    assert correct_token("go", high, {"hello", "go"}, .85, .2)[0] == "go"
    assert correct_token("hello", high, {"hello", "go"}, .85, .2)[0] == "hello"
    assert correct_token("dkssud", FixedPrediction("ko_from_en", .1), set(), .85, .2)[0] == "dkssud"
    assert correct_token("ㅗ디ㅣㅐ", FixedPrediction("en_from_ko"), set(), .85, .2)[0] == "hello"
    assert correct_token("🙂", high, set(), .85, .2)[0] == "🙂"
    assert correct_token("a" * (INPUT_LENGTH+1), high, set(), .85, .2)[0] == "a" * (INPUT_LENGTH+1)
    print("PASS: 11,172 Korean syllable round-trips, normalization, model forward/backward, padding, selective correction")


if __name__ == "__main__":
    main()
