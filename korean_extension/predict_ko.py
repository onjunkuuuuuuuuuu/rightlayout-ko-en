"""Interactive token-level classifier and conservative keyboard correction."""
import argparse
from pathlib import Path
import re

import torch

from common import ROOT, CLASSES, INPUT_LENGTH, UNK_IDX, KoreanTransformer, encode, tokenize, check_metadata
from layout import en_to_ko, ko_to_en


def correct_token(text, model, known_english, threshold, margin):
    tokens = tokenize(text)
    if len(tokens) > INPUT_LENGTH:
        return text, "입력 길이 초과: 유지"
    if UNK_IDX in tokens:
        return text, "지원하지 않는 문자 포함: 유지"
    with torch.inference_mode():
        probabilities = model(torch.tensor([encode(text)], dtype=torch.long)).softmax(-1)[0]
    scores, indices = probabilities.topk(2)
    label = CLASSES[indices[0].item()]
    score = scores[0].item()
    details = f"{label}, 점수 {score:.1%}"
    letters = text.strip(".,!?;:\"'()[]{}")
    if letters.isascii() and letters.isalpha() and letters.lower() in known_english:
        return text, details + " | 등록된 영어 단어: 유지"
    if label not in ("ko_from_en", "en_from_ko"):
        return text, details + " | 유지"
    if score < threshold or score - scores[1].item() < margin:
        return text, details + " | 판단 보류: 유지"
    if label == "ko_from_en" and re.search(r"[A-Za-z]", text):
        return en_to_ko(text), details + " | 한국어로 변환"
    if label == "en_from_ko" and re.search(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", text):
        return ko_to_en(text), details + " | 영어로 변환"
    return text, details + " | 유지"


def main(args):
    torch.set_num_threads(2)
    model, known_english = None, set()
    if not args.convert_only:
        if not args.model.exists():
            raise FileNotFoundError("model_ko.pth가 없습니다. train_ko.py를 먼저 실행하거나 --convert-only를 사용하세요.")
        checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
        check_metadata(checkpoint)
        if checkpoint.get("smoke_test"):
            raise ValueError("실행 검사 전용 모델입니다. 전체 데이터로 학습해주세요.")
        model = KoreanTransformer()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        known_english = set(checkpoint.get("english_words", []))
        print(f"모델: {args.model.name} | 저장된 검증 정확도: {checkpoint['metrics']['accuracy']:.2%}")
    print("입력 예: dkssud / 안녕 / hello / 오늘 dkssud 하세요")
    print("/한글 dkssud : 직접 한글 변환 | /영어 안녕 : 직접 영문 키 변환 | exit : 종료")
    print("자동 모드는 단어별 판단입니다. 문맥 모델은 아직 적용하지 않았습니다.")
    try:
        while True:
            text = input("\n입력: ")
            if text.strip().lower() == "exit":
                break
            if not text.strip():
                continue
            if text.startswith("/한글 "):
                print("변환 결과:", en_to_ko(text[4:]))
                continue
            if text.startswith("/영어 "):
                print("변환 결과:", ko_to_en(text[4:]))
                continue
            if args.convert_only:
                print("변환 결과:", en_to_ko(text))
                continue
            pieces, details = [], []
            for token in re.split(r"(\s+)", text):
                if not token or token.isspace():
                    pieces.append(token)
                    continue
                converted, reason = correct_token(token, model, known_english, args.threshold, args.margin)
                pieces.append(converted)
                details.append(f"  {token!r} → {converted!r}: {reason}")
            print("결과:", "".join(pieces))
            print("\n".join(details))
    except (EOFError, KeyboardInterrupt):
        print("\n테스트 종료")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "model_ko.pth")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--convert-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or not 0 <= args.margin <= 1:
        parser.error("threshold와 margin은 0~1이어야 합니다.")
    main(args)
