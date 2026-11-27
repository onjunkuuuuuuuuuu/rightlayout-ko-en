"""Hangul keyboard correction with an optional choice for short disputed tokens."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "korean_round3"))
from automatic import automatic_result
from predict_semantic import SemanticCorrector
from semantic import DecisionHead, feature_tensor, torch, VERSION, FEATURE_DIM

class Reviewer:
    def __init__(self):
        self.context = SemanticCorrector()
        ck = torch.load(ROOT/"korean_round3/models/word_control.pt", weights_only=True, map_location="cpu")
        assert ck["version"] == VERSION and ck["base_hash"] == self.context.words.sha256 and ck["feature_dim"] == FEATURE_DIM and not ck["use_semantic"]
        self.word = DecisionHead().eval()
        self.word.load_state_dict(ck["state_dict"])
        self.threshold = ck["threshold"]

    @torch.inference_mode()
    def inspect(self, text):
        _, details = self.context.correct(text)
        short = [d for d in details if len(d["target"]) <= 3]
        if short:
            rows = [{"target": d["target"]} for d in short]
            x = feature_tensor(rows,self.context.words,None,False)
            scores = self.word(x).softmax(-1)[:,1].tolist()
            for d,score in zip(short,scores):
                d["review"] = (score >= self.threshold) != d["changed"]
        return details

def render(text, details, approved=()):
    for d in reversed(details):
        replacement = d["output"]
        if d.get("review"):
            replacement = d["candidate"] if d["start"] in approved else d["target"]
        text = text[:d["start"]]+replacement+text[d["end"]:]
    return text

def main():
    import argparse
    parser = argparse.ArgumentParser(description="한영 자판 교정 데모")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--auto", action="store_true", help="자동 교정 (기본값)")
    modes.add_argument("--review", action="store_true", help="짧은 단어의 후보를 직접 선택")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.review:
        reviewer = Reviewer()
    else:
        model = SemanticCorrector()
    print(("후보 확인" if args.review else "자동 교정") + " · 문장을 입력하세요. 직전 입력 보기 /원문 · 종료 exit")
    last_input = None
    try:
        while True:
            text = input("입력: ")
            if text.strip().lower() == "exit": break
            if not text.strip(): continue
            if text.strip() == "/원문":
                if last_input is None:
                    print("아직 입력한 문장이 없어요.")
                else:
                    print("직전 입력:", last_input)
                continue
            last_input = text
            if not args.review:
                print("결과:", automatic_result(model, text))
                continue
            details = reviewer.inspect(text)
            choices = [d for d in details if d.get("review")]
            approved = set()
            if choices:
                print("현재 결과:",render(text,details))
                for d in choices:
                    while True:
                        answer = input(f"{d['target']} → {d['candidate']}  [y 입력 후 Enter = 변경 / Enter만 = 유지] ").strip().lower()
                        if answer == "exit":
                            return
                        if answer in ("y", "yes", "예"):
                            approved.add(d["start"])
                            break
                        if answer in ("", "n", "no", "아니요"):
                            break
                        print("지금은 위 단어를 선택할 차례예요. 다음 문장은 ‘입력:’이 뜨면 넣어 주세요.")
            print("결과:",render(text,details,approved))
    except (EOFError, KeyboardInterrupt):
        print()

if __name__ == "__main__": main()
