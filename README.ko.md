# KAMPA: Knowledge Amalgamation with Meta-classifier-guided Pseudo-label Assignment

[English](README.md) | 한국어

KAMPA는 새 정답 라벨이 조금밖에 없을 때 고정된 이진 교사 여덟 개를 다시 활용해 주거 공간과 환경 소리를 아홉 클래스로
분류한다. 이 저장소에는 코드, 데이터 목록, 공개 가중치가 있다.

Su Jin Ahn, Haeng Woon Kim, Ji Su Park (원고 준비 중)

## 방법

1. 이진 교사 여덟 개(EfficientAT mn10, 지정된 소리마다 하나)가 모든 클립에 점수를 매긴다.
2. 정답 클립으로 학습한 메타분류기가 교사 여덟 개의 점수를 아홉 클래스의 분포로 바꾼다
   (`model/make_combiner_labels.py`).
3. 선택된 정답 없는 클립마다 가짜 정답 하나 또는 후보 라벨 두 개를 신뢰도 가중치와 함께 준다.
4. EfficientAT mn10 백본에 선형 헤드를 붙인 학생 모델 하나를 정답 클립과 이 가짜 정답으로 학습한다
   (`model/train_mark5.py`). 추론할 때는 학생 모델만 돌린다.

아홉 클래스는 `heavy_impact`, `dragging`, `construction`, `machine_noise`, `speech`, `water_toilet`, `water_shower`,
`dog_bark`, `others`이며, [`data/README.md`](data/README.md)에 각 클래스를 설명했다.

## 결과

아래 표는 시험 데이터 430개 클립에서 시드 1부터 5까지 다섯 번 실행한 평균 ± 표준편차다. 예측은 아홉 클래스 확률 가운데
가장 큰 것을 고른다. 비교모델은 정답 클립으로 학습하고, KAMPA는 정답 없는 클립 2,000개도 함께 쓴다.

| 정답 클립 수 | 모델 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|---|
| 200 | KAMPA | 0.9316 ± 0.0102 | 0.9341 ± 0.0096 | 0.9316 ± 0.0102 | 0.9314 ± 0.0098 |
| 200 | EfficientAT | 0.8628 ± 0.0188 | 0.8657 ± 0.0189 | 0.8628 ± 0.0188 | 0.8601 ± 0.0202 |
| 200 | CED-Tiny | 0.8577 ± 0.0125 | 0.8601 ± 0.0117 | 0.8577 ± 0.0124 | 0.8561 ± 0.0120 |
| 200 | PANNs | 0.8014 ± 0.0172 | 0.8047 ± 0.0113 | 0.8014 ± 0.0172 | 0.7932 ± 0.0210 |
| 2000 | KAMPA | 0.9679 ± 0.0010 | 0.9691 ± 0.0014 | 0.9680 ± 0.0010 | 0.9682 ± 0.0012 |
| 2000 | EfficientAT | 0.9642 ± 0.0039 | 0.9651 ± 0.0038 | 0.9643 ± 0.0039 | 0.9643 ± 0.0039 |
| 2000 | CED-Tiny | 0.9544 ± 0.0063 | 0.9558 ± 0.0057 | 0.9545 ± 0.0063 | 0.9545 ± 0.0065 |
| 2000 | PANNs | 0.9056 ± 0.0194 | 0.9098 ± 0.0174 | 0.9057 ± 0.0194 | 0.9040 ± 0.0222 |

[`results/four_results_test.md`](results/four_results_test.md)에 논문의 결과표 네 가지가 있다. 정답 200, 500, 1,000,
2,000개에서의 라벨 효율, 정답 없는 클립 수에 따른 결과, 다른 모델과의 비교, 지식 융합 단계의 이득이다.
`scripts/reproduce_results.sh`는 저장된 실행별 출력으로 이 표를 다시 만들고, 다시 만든 파일이 저장된 파일과 바이트
단위로 같은지 확인한다.

```bash
bash scripts/reproduce_results.sh    # rebuilds results/four_results_* from results/runs/
```

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `model/` | 학습, 평가, 교사 점수 계산, 메타분류기, 실험 실행기, 결과표 |
| `vild/`, `shared_vild/`, `utils/` | `model/`이 쓰는 모델, 데이터 파서, 설정 코드 |
| `teacher_mn10/` | 이진 mn10 교사의 학습 코드. 교사의 데이터 목록, 출처, 저장된 결과는 [KAMPA-binary-teachers](https://github.com/KAMPA-audio/KAMPA-binary-teachers)에 있다 |
| `third_party/efficientat/` | EfficientAT mn10 모델 코드(MIT License, 해당 폴더의 LICENSE 참고) |
| `preprocessing/` | 오디오 클립을 자르고, 표본화율을 바꾸고, 검사하는 도구 |
| `reproducibility/` | 외부 교사 데이터의 후보 목록, 관문 보고서, 내려받기 도구 |
| `dataset_*.csv`, `data/` | 코드가 읽는 목록 파일, 전체 출처 엑셀을 포함한 클립 출처, 데이터 이용 안내 |
| `resources/` | 교사 목록 파일(교사 가중치는 릴리스에 있다) |
| `notebooks/` | 실험에 쓴 Colab 노트북의 국문판과 영문판(아래 노트북 절 참고) |
| `results/` | 결과표 네 가지와 그림, 그리고 표를 만드는 실행별 출력이 든 `results/runs/` |
| `experiments/additional_20261114/` | 추가 실험인 구성 요소 비교, 전체 분포 증류, 교사 학습 라벨 오라클, 출처 묶음 재분할, 짝지은 신뢰구간 |
| `baselines/` | 비교모델 EfficientAT mn10, PANNs CNN6, CED-Tiny |
| `tests/` | 구현 점검 |
| `scripts/` | `download_weights.sh`, `reproduce_results.sh` |

## 설치

코드는 Python 3.8에서 돈다. 로컬 CPU 점검에 쓴 패키지 판은 `requirements.txt`에 고정했고, 학습은 Google Colab의 NVIDIA
L4 GPU에서 했다.

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip wheel setuptools
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## 가중치

[Release v1.0.0](https://github.com/KAMPA-audio/KAMPA/releases/tag/v1.0.0)에는 결과표에 쓴 학생 체크포인트 40개(설정 8개,
설정마다 시드 1부터 5까지)와 이진 mn10 교사 여덟 개가 있다.

```bash
bash scripts/download_weights.sh
```

이 스크립트는 학생을 `model/`에, 교사를 `resources/`에 놓고, EfficientAT mn10 AudioSet 가중치
(`weights/mn10_as_mAP_471.pt`, EfficientAT release v0.0.1)를 내려받은 뒤 파일마다 SHA-256을 확인한다.

## 데이터

저장소에는 오디오가 없다. [`data/README.md`](data/README.md)에 출처 모음과 라이선스, 클립마다의 출처, 오디오 폴더를 다시
만드는 방법을 적었다.

## 실험 실행

오디오를 다시 만들고 가중치를 내려받은 뒤 아래 단계를 실행한다. 저장소가 실험에 쓴 Colab 폴더
(`/content/drive/MyDrive/NewProject/codes/experiments/KAMPA`) 밖에 있으면 첫 명령이 목록 파일의 경로를 오디오 위치로
바꾼다.

```bash
python scripts/set_data_root.py                                             # audio in <repo>/data_labeled, data_unlabeled, data_val, data_test
python model/make_teacher_scores.py --teacher_kind mn10                    # teacher score and feature caches in plots/
python model/make_combiner_labels.py --scores plots/teacher_scores_mn10.csv # meta-classifier pseudo-labels per label budget and seed
python model/label_freshness.py                                             # hash chain from teacher to scores to pseudo-labels
python model/run_experiments.py --mark_version mark5.2 --preset cmb --cmb_paper --seeds 1 2 3 4 5   # 40 student runs
python model/make_four_results.py --baseline_root baselines                 # the four result tables
```

`run_experiments.py`는 체크포인트가 현재 데이터 목록과 코드로 학습된 경우에만 그 실행을 건너뛰므로, 이 명령은 공개된
체크포인트를 다시 학습한다. 공개된 체크포인트를 평가하려면 그 실행의 인자로 `model/eval.py`를 부른다. 아래 예는 정답
전부, 정답 없는 클립 2,000개, 시드 1인 실행을 평가한다.

```bash
python model/eval.py --split test --seed 1 --unlabeled_n 2000 --pseudo_source cmb \
    --linear_head --head_pretrained_hidden --hard_weight 1.0 --teacher_seg_mean --teacher_clean_view \
    --bg_weight 0 --student_raw_wave --joint_forward
```

CPU에서 이 명령은 그 실행에 저장된 시험 예측을 시험 클립 430개에서 다시 내며, 클래스 확률은 GPU 실행과 0.01 미만으로
다르다. 정답 없는 클립 2,000개를 쓴 20개 실행(정답 200, 500, 1,000, 2,000개와 시드 1부터 5까지)의 저장된 시험 예측은
`experiments/additional_20261114/statistics/원자료/KAMPA/`에 있다. 이 파일들은 `speech`를 예전 이름인 `talking`으로
적었고(열 `Prob_talking`, 라벨 `talking`), 새로 평가하면 `speech`로 쓴다. 다른 체크포인트는 파일 이름의 각 부분이
인자 하나를 뜻한다. `_l200`은 `--labeled_n 200`이고, 이름에 `_l` 부분이 없으면 정답 2,000개를 모두 쓴 실행이다.
`_u500`은 `--unlabeled_n 500`이다. `_pscmb`와 `_psfix`는 각각 `--pseudo_source cmb`와 `fix`이며, 이름에 `_ps` 부분이
없으면 이 인자를 빼고 실행한다. `_s3`은 `--seed 3`이다.

비교모델은 각 폴더에서 저장소 최상위를 오디오 위치로 두고 실행한다.

```bash
cd baselines/Baseline_EfficientAT_mn10
python run_experiments.py --phase main --conds sup --labeled_ns 0 1000 500 200 --seeds 1 2 3 4 5 --data_root ../..   # 0 = all labels
```

## 노트북

`notebooks/`의 노트북은 실험을 돌린 Colab 실행 기록이다. 노트북은 저장소가
`/content/drive/MyDrive/NewProject/codes/experiments/KAMPA`에 있고 그 옆에 교사 저장소 `Mark4.1`부터 `Mark4.8`까지와
`Baseline_*` 폴더가 있다고 보고, 단계마다 파일 해시를 확인한다. 목록 파일을 2026-11-18에 다시 썼으므로(경로와 클래스
이름 `speech`), 저장된 교사 점수, 가짜 정답, 실행 출력은 지금의 목록 파일과 맞지 않는다. 노트북마다 영문판이 있으며, 영문판의 코드는
주석과 출력 문구만 다르다. 아래 표는 지금 노트북을 실행하면 일어나는 일이다.

| 노트북(영문판) | 지금 실행하면 일어나는 일 |
|---|---|
| `1 교사 점수·채택 관문`(`1 Teacher scores and adoption gate`) | 교사를 가져오고 교사 점수 캐시를 다시 만든다 |
| `2 Mark5.3 본실험 40회`(`2 Mark5.3 main experiment 40 runs`) | 노트북 4가 이 노트북을 대신하므로 설계대로 셀 3에서 멈춘다 |
| `3 비교모델 60회`(`3 Comparison models 60 runs`) | 비교 실행 60개를 모두 다시 학습하며, 실행마다 옛 요약과 예측 파일을 먼저 지운다 |
| `4 Mark5.3 라벨 없음 0 5회·결과물 4개`(`4 Mark5.3 zero unlabeled 5 runs and four results`) | 가짜 정답이 새 교사 점수보다 먼저 만들어졌으므로 학습 전에 셀 5에서 `[STALE]`로 멈춘다 |
| `5 비교모델 평가만 60회(argmax)`(`5 Comparison models evaluation only 60 runs (argmax)`) | 비교 실행을 다시 학습해야 하므로 셀 4에서 멈춘다 |

`experiments/additional_20261114/`의 노트북은 원래 드라이브 구성에서 돌린 추가 실험의 기록이며, 이 노트북들에도 영문판이 있다. 그때의 목록 파일 해시를
고정해 두었으므로 지금의 목록 파일로 실행하면 멈춘다.

## 검사

```bash
python model/verify_release.py --source_only    # code files against source_manifest.json
```

`scripts/download_weights.sh`를 실행한 뒤에는 `python model/verify_release.py`가 코드, 목록 파일, 모든 가중치를 확인하고
`python tests/verify_release_contract.py`가 릴리스 구성을 확인한다. 두 검사는 목록 파일이 원래 경로 앞부분을 그대로
갖고 있어야 하므로, `scripts/set_data_root.py`보다 먼저 실행하거나 `git checkout`으로 파일을 되돌린 뒤 실행한다.
`tests/`의 다른 스크립트는 오디오도 있어야 하며, 예를 들면
`python tests/verify_single_classifier.py --source-root . --audio-root .`이다.

## 라이선스

이 저장소의 코드는 [PolyForm Noncommercial License 1.0.0](LICENSE)으로 공개한다. `third_party/`와
`baselines/*/third_party/`는 각자의 라이선스를 따르고, 오디오 모음은 제공처의 이용 조건을 따른다(`data/README.md`
참고).

## 인용

인용 정보는 [`CITATION.cff`](CITATION.cff)에 있다.
