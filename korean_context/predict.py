"""Default to the better English-preserving word model; context is preview-only."""
import argparse
import torch

from shared import ROOT
from predict_context import Corrector
from layout import en_to_ko,ko_to_en


def main(args):
    torch.set_num_threads(2)
    path=ROOT/"models"/("context.pt" if args.context_preview else "token_only.pt")
    corrector=Corrector(path)
    if args.context_preview:
        print("문맥 모델 실험 모드: 결과는 제안으로만 표시합니다.")
        print("평가에서 정상 영어 오교정이 늘어 기본 자동 교정으로 채택하지 않았습니다.")
    else:
        print("데이터 확장 단어 모델: 정상 영어 보존을 우선한 검증 기준을 사용합니다.")
        print("go처럼 양쪽 의미가 가능한 단어는 문맥에 따른 교정을 보장하지 않습니다.")
    print("입력 예: 오늘 dkssud 하세요 / 오늘 Python 공부 / go 버튼 눌러")
    print("직접 변환: /한글 dkssud | /영어 안녕 | 종료: exit")
    try:
        while True:
            text=input("\n입력: ")
            if text.strip().lower()=="exit":break
            if not text.strip():continue
            if text.startswith("/한글 "):
                print("변환 결과:",en_to_ko(text[4:]));continue
            if text.startswith("/영어 "):
                print("변환 결과:",ko_to_en(text[4:]));continue
            output,details=corrector.correct(text)
            if args.context_preview:
                print("원문:",text)
                print("문맥 모델 제안:",output)
            else:print("결과:",output)
            for item in details:
                print(f"  {item['target']} → {item['output']} | 교정 점수 {item['score']:.1%}")
    except (EOFError,KeyboardInterrupt):print("\n테스트 종료")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--context-preview",action="store_true")
    main(parser.parse_args())
