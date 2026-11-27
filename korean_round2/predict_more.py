"""Compare previous and additional-data heads without changing earlier programs."""
import argparse
import torch
from bridge import ROOT,CONTEXT_ROOT
from predict_context import Corrector
from layout import en_to_ko,ko_to_en


def main(args):
    torch.set_num_threads(2)
    folder=CONTEXT_ROOT/"models" if args.previous else ROOT/"models"
    corrector=Corrector(folder/("context.pt" if args.context_preview else "token_only.pt"))
    print(("이전" if args.previous else "영화평 추가 학습")+" 모델")
    print("문맥 모드는 제안만 표시합니다." if args.context_preview else "단어별 자동 교정 모드입니다.")
    print("/한글 dkssud | /영어 안녕 | 종료 exit")
    try:
        while True:
            text=input("\n입력: ")
            if text.strip().lower()=="exit":break
            if not text.strip():continue
            if text.startswith("/한글 "):print("변환 결과:",en_to_ko(text[4:]));continue
            if text.startswith("/영어 "):print("변환 결과:",ko_to_en(text[4:]));continue
            output,details=corrector.correct(text)
            if args.context_preview:print("원문:",text);print("문맥 모델 제안:",output)
            else:print("결과:",output)
            for d in details:print(f"  {d['target']} → {d['output']} | 교정 점수 {d['score']:.1%}")
    except (EOFError,KeyboardInterrupt):print("\n테스트 종료")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--context-preview",action="store_true")
    parser.add_argument("--previous",action="store_true");main(parser.parse_args())
