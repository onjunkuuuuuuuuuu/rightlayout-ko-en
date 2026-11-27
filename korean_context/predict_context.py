"""Selective Latin-keyboard -> Korean correction using surrounding text."""
import argparse
from pathlib import Path
import re

import torch

from shared import ROOT,VERSION,ALPHABET,CONTEXT_SIDE,WORD_DIM,TARGET_RE,FrozenFeatures,DecisionModel,context_ids
from layout import en_to_ko,ko_to_en

PROTECTED = re.compile(r"`[^`]*`|(?:https?://|www\.)\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Za-z0-9_-]+\.(?:py|swift|js|ts|json|csv|txt|md|com|org|net|io)\b")


class Corrector:
    def __init__(self,path=None,threshold=None):
        self.frozen=FrozenFeatures()
        self.path=Path(path or ROOT/"models/context.pt")
        checkpoint=torch.load(self.path,map_location="cpu",weights_only=True)
        if checkpoint.get("version")!=VERSION or checkpoint["base_hash"]!=self.frozen.sha256:
            raise ValueError("학습 때 사용한 기존 한국어 모델과 현재 파일이 다릅니다. README의 재학습 안내를 확인하세요.")
        if checkpoint["alphabet"]!=ALPHABET or checkpoint["context_side"]!=CONTEXT_SIDE or checkpoint["word_dim"]!=WORD_DIM:
            raise ValueError("학습과 예측의 전처리 설정이 다릅니다.")
        self.model=DecisionModel(checkpoint["use_context"])
        self.model.load_state_dict(checkpoint["state_dict"]);self.model.eval()
        self.threshold=checkpoint["threshold"] if threshold is None else threshold
        self.use_context=checkpoint["use_context"]

    @torch.inference_mode()
    def correct(self,sentence):
        protected=[m.span() for m in PROTECTED.finditer(sentence)]
        matches=[m for m in TARGET_RE.finditer(sentence) if 2<=len(m.group())<=30
                 and not any(m.start()<end and start<m.end() for start,end in protected)]
        if not matches:return sentence,[]
        self.frozen.prepare([m.group() for m in matches])
        words=torch.stack([self.frozen.get(m.group()) for m in matches])
        contexts=torch.tensor([context_ids(sentence,m.start(),m.end()) for m in matches])
        scores=self.model(words,contexts).softmax(-1)[:,1].tolist()
        details=[]
        for m,score in zip(matches,scores):
            candidate=en_to_ko(m.group())
            replace=score>=self.threshold
            details.append({"start":m.start(),"end":m.end(),"target":m.group(),
                            "candidate":candidate,"score":score,"changed":replace,
                            "output":candidate if replace else m.group()})
        result=sentence
        for d in reversed(details):result=result[:d["start"]]+d["output"]+result[d["end"]:]
        return result,details


def main(args):
    torch.set_num_threads(2)
    corrector=Corrector(args.model,args.threshold)
    print("한국어 문맥 교정 실험 | 모델:",corrector.path.name)
    print(f"검증 데이터에서 선택한 교정 기준: {corrector.threshold:.6f}")
    print("영문 입력 부분과 주변 문자를 함께 봅니다. 실제 사용자 데이터에서 검증된 완성품은 아닙니다.")
    print("예: 오늘 dkssud 하세요 / 오늘 Python 공부 / go 버튼 눌러")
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
            print("결과:",output)
            for item in details:
                print(f"  {item['target']} → {item['output']} | 교정 점수 {item['score']:.1%}")
    except (KeyboardInterrupt,EOFError):print("\n테스트 종료")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,default=ROOT/"models/context.pt")
    parser.add_argument("--threshold",type=float)
    args=parser.parse_args()
    if args.threshold is not None and not 0<=args.threshold<=1:parser.error("threshold는 0~1이어야 합니다.")
    main(args)
