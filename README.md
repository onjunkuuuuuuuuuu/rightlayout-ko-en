# 한영 혼용 문장의 자판 오류 교정

Python 3.12 환경에서 압축을 풀고 이 README가 있는 폴더에서 다음을 실행한다.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python korean_round3/download_model.py
    python final_review/review.py

모델 다운로드는 처음 한 번 실행한다. 이미 같은 모델을 보유했다면 korean_round3/pretrained/에 해당 버전의 파일을 복사해도 된다. 문장을 입력하면 자동으로 교정한다. --review를 붙인 선택형 모드에서는 짧은 단어의 판단이 갈릴 때 y로 적용하고 Enter로 유지한다. exit로 종료한다.

## 구성과 출처

- 원본 https://github.com/chernistry/RightLayout (Apache 2.0). train.py의 문자 Transformer와 생성기를 바탕으로 한국어 자모 처리, 문맥 특징, 선택형 교정을 추가했다.
- 자판 변환 구현은 https://github.com/738/inko 에서 가져와 수정했다. INKO-LICENSE.txt를 포함한다.
- 한국어 사전학습 모델 https://huggingface.co/monologg/koelectra-small-v3-discriminator 의 고정 버전은 pretrained_manifest.json에 있다. 원 배포처에서 다운로드한다.
- 학습 자료는 Tatoeba 한영 문장(https://www.manythings.org/anki/), NSMC(https://github.com/e9t/nsmc), Cornell Sentence Polarity(https://www.cs.cornell.edu/people/pabo/movie-review-data/)에서 구성했다.
- 예측 실행에 필요한 한국어 모델과 두 분류기, 단계별 구현 참조 코드, 발표 PDF를 포함한다. 전체 학습 재현에는 원문 데이터와 중간 학습 산출물이 별도로 필요하다.

자동 모드에서 단독 go와 반복형은 원문을 유지한다. /원문으로 마지막 입력을 확인할 수 있다. 세부 사례는 final_review/의도_모호성_실험기록.md에 있다.
