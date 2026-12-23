# 추가 실험(2026-11-14)

[English](README.md) | 한국어

이 폴더에는 KAMPA의 구성 요소와 평가에 대한 추가 실험 다섯 가지의 코드, 노트북, 결과가 있다. 실험 1부터 4까지는 Google
Colab(NVIDIA L4)에서 돌린 학습 150회이며 2026-11-16에 끝났다. 실험 5는 본실험의 시험 예측으로 95% 신뢰구간을 계산한다.

| 번호 | 실험 | 노트북 또는 코드 |
|---|---|---|
| 1 | 메타분류기와 두 후보 손실을 넣고 빼는 2 × 2 비교 | `notebooks/01_피드백1~3_추가실험.ipynb` |
| 2 | 교사의 전체 분포를 쓰는 증류(full-q) | `notebooks/01_피드백1~3_추가실험.ipynb` |
| 3 | 교사 학습 라벨을 더한 오라클을 정답 클립으로 학습한 학생과 비교 | `notebooks/01_피드백1~3_추가실험.ipynb` |
| 4 | 출처 묶음으로 나눈 세 분할, 학습 시드 다섯 개, KAMPA와 EfficientAT | `notebooks/02_피드백4_출처별_재분할검증.ipynb` |
| 5 | 시험 데이터의 출처 묶음을 다시 뽑아 구한 95% 신뢰구간 | `statistics/재계산_paired_statistics.py` |

파일 이름과 코드 주석은 한국어다. 노트북마다 영문판(`notebooks/01_feedback_1_to_3_additional_experiments.ipynb`,
`notebooks/02_feedback_4_source_group_resplit.ipynb`)이 있으며, 영문판의 코드는 주석과 출력 문구만 다르다.

## 구성

| 경로 | 내용 |
|---|---|
| `results/` | 실험 1부터 4까지 150회의 표 11개와 그림 4개, 해시를 확인한 원자료 출력, 표를 만드는 코드, 결과 검토, Colab에서 돌린 그대로의 노트북 두 개 |
| `statistics/` | 실험 5의 신뢰구간, 예측 CSV 40개, 출처 묶음, 이를 다시 계산하는 코드 |
| `notebooks/` | 실험 1부터 4까지의 국문판과 영문판 노트북, 묶은 실행 코드(`KAMPA_추가실험_실행코드.zip`), 집계 스크립트(`KAMPA_결과집계.py`) |
| `src/` | zip에 묶은 코드와 입력, 출처 메타데이터 |
| `tests/` | 구현 점검 |
| `tools/` | 노트북 생성기, 패키지 검사, 출처 메타데이터 생성기 |
| `docs/실행방법.txt` | 노트북 실행 순서와 살펴볼 파일 |

## 조건

- 고정 결합은 학습하지 않는 odds 기반의 아홉 클래스 규칙이다.
- full-q 증류는 온도 T = 1을 쓴다. `soft_selected`는 선택한 클립과 그 가중치를 그대로 두고, `soft_all`은 정답 없는
  클립 전체에 같은 가중치를 준다.
- 오라클은 클립 출처에서 복원한 교사 학습 라벨을 학습 데이터에 더한다. KAMPA는 이 라벨을 쓸 수 없으므로 오라클은 감독
  정보를 더 쓴 참고 성능이다.
- 정답 클립 수 N은 200 또는 2,000이다. 실험 1부터 3까지는 90회, 실험 4는 60회다.
- 저장된 교사 점수를 다시 쓰고, 메타분류기만 정답 부분집합마다 다시 학습한다. 노트북은 학습 전에 입력 클립 4,860개,
  교사 여덟 개, 점수 CSV와 JSON에 기록된 입력 판을 확인한다.

대조군을 포함한 모든 조건을 이 실행 코드로 새로 학습하고, 비교에는 이 회차를 쓴다. 노트북의 첫 셀이 조건을 자세히 설명한다.

## 노트북 실행

노트북은 실험의 드라이브 구성(`/content/drive/MyDrive/NewProject/codes/experiments/Mark5.3`, 묶은 실행 코드와 집계
스크립트가 같은 `notebooks/` 폴더에 있음)을 가정하고, 이 두 파일과 목록 파일의 SHA-256을 노트북에 적힌 값과 대조한다.
`docs/실행방법.txt`에 순서와 살펴볼 파일이 있다.

결과는 옆 폴더 `KAMPA_feedback_20261114_v2/<environment hash>/<1_3 or 4>`에 쓰며, 하드웨어와 라이브러리 환경마다 폴더가 따로
생긴다. 같은 설정으로 다시 돌리면 마지막으로 저장한 에폭에서 이어 가고, 출력 파일 11개가 모두 해시와 맞는 회차는 건너뛴다.
회차 식별값에는 묶은 .py 파일의 해시가 들어간다.

`notebooks/KAMPA_결과집계.py`는 결과를 모아 N마다 Accuracy, Macro Precision, Macro Recall, Macro F1을 보고한다. 이 스크립트는
시험 클립 수(`n_test`)를 정답 클립 수 N과 따로 두며, `src/feedback_core.py`의 `aggregate` 함수는 이 두 값을 같은 열 `n`에
쓴다.

## 입력 파일

모델이 읽는 오디오와 원본 파일은 WAV 인코딩이 달라 해시가 다를 수 있고, `src/audio_inputs.csv`가 두 해시를 모두 기록한다.
`unlabeled_1358.wav`는 본실험에 쓴 판의 클립이다.

## 실험 5

신뢰구간은 학습한 시드 모델 다섯 개를 고정하고 시험 데이터의 출처 묶음을 다시 뽑아 구하므로, 이 데이터셋 안에서 시험 녹음을
고르는 데서 오는 불확실성을 나타낸다. EfficientAT 예측 파일의 드라이브 위치는 `statistics/EfficientAT_Drive_출처.json`에 있다.
이 예측은 입력 경로, 실행 로그, 예측 정확도로 본실험의 회차와 맞췄다.

## 다시 계산하기

이 폴더에서 다음을 실행한다.

```bash
python statistics/재계산_paired_statistics.py
python -m pytest -q tests
python tools/verify_package.py
```

이 명령에는 Python 3.10 이상, 서로 맞는 torch, torchaudio, torchvision, `src/requirements.txt`, pytest, nbformat이 필요하고,
출처 메타데이터 생성기에는 openpyxl도 필요하다. `tools/build_notebooks.py`는 `src/`와 같은 zip과 그 SHA-256을 고정한 국문
노트북 두 개를 만든다. 노트북의 글은 이 생성 뒤에 고쳤고 영문 노트북도 그때 더했으므로, 다시 생성하면 고치기 전의 국문 글이
나온다. 이 폴더의 파일을 바꾼 뒤에는 `tools/verify_package.py --refresh`로 `release_manifest.json`을 다시 쓴다.
