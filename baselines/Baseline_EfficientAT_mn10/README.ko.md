# EfficientAT mn10 비교모델

[English](README.md) | 한국어

이 폴더는 KAMPA가 쓰는 정답, 검증, 시험 클립으로 EfficientAT mn10 모델을 미세조정한다. EfficientAT mn10(Schmid et al., ICASSP 2023)은 AudioSet으로 사전학습한 MobileNetV3(width 1.0, 매개변수 4.88M)이다. 32 kHz 오디오와 mel 128개를 입력으로 받고, 분류 헤드는 저자들의 `get_model(num_classes=9)` MLP 헤드다.

## 학습 설정

모든 층을 Adam(학습률 1e-4, weight decay 1e-4), 배치 크기 16, 정답 라벨의 교차 엔트로피로 미세조정한다.
ReduceLROnPlateau(factor 0.5, patience 3)가 검증 손실을 따라가고, 학습은 검증 손실이 10에폭 동안 낮아지지 않거나
80에폭에 이르면 멈추며, 검증 손실이 가장 낮은 체크포인트로 평가한다. SpecAugment는 주파수 마스크 두 개(mel의 8/64)와
시간 마스크 두 개(프레임의 16/101)를 건다. 예측은 아홉 클래스 확률 가운데 가장 큰 것을 고른다(`common/others_rule.py`의
`DECISION_POLICY = "argmax_v1"`).

정답 클립 200, 500, 1,000, 2,000개와 시드 1부터 5까지, 모두 20회 학습한다. 정답 클립의 부분집합은 `common/data.py`의
`select_labeled_subset`이 뽑는다.

## 사전학습 가중치

`weights/mn10_as_mAP_471.pt`, EfficientAT release v0.0.1(MIT License, 19.7 MB):

`third_party/efficientat/`에는 fschmid56/EfficientAT의 모델과 전처리 파일이 있다(MIT License, `SOURCE.md` 참고). torchvision이 필요하다(`torchvision.ops.misc.ConvNormActivation`).

## 실행

목록 파일 `dataset_*.csv`는 저장소 최상위의 목록 파일과 같은 분할을 담는다. 코드는 먼저 적힌 경로를 열고, 없으면
`--data_root` 아래에서 같은 뒷부분 경로(`data_labeled/<class>/<file>` 등)를 찾는다(`common/paths.py`).

```bash
python run_experiments.py --phase main --conds sup --labeled_ns 0 1000 500 200 --seeds 1 2 3 4 5 --data_root ../..   # 0 = all 2,000 labeled clips
python make_argmax_summary.py                                                  # writes the test metrics per run to plots/argmax_summary_efficientat_mn10_sup_adam_test.csv
python train.py --cond sup --seed 1 --max_clips 16 --epochs 1                  # quick check (run name ends in _smoke)
```

`run_experiments.py`는 체크포인트, 완료 표식, 지표 요약이 모두 있는 회차를 건너뛰므로, 끊긴 세션은 같은 명령으로 이어
간다. 오디오 파일을 찾지 못하면 멈춘다.

## 출력

회차 이름은 `efficientat_mn10_sup_adam[_l<labeled clips>]_s<seed>`이고 이름 규칙은 `common/naming.py`에 있다. 이름에 `_l` 부분이
없으면 정답 클립 2,000개를 모두 쓴 회차다.

| 파일 | 내용 |
|---|---|
| `model/<run>.pth` | 검증 손실이 가장 낮은 체크포인트 |
| `plots/loss_history_<run>.csv` | 에폭별 손실(완료 표식) |
| `plots/performance_summary_<run>[_val].csv` | 시험(검증) 데이터의 Accuracy, Macro Precision, Macro Recall, Macro F1과 그 밖의 지표 |
| `plots/prediction_details_<run>.csv` | 시험 클립마다의 예측과 클래스 확률 |
| `logFiles/` | 학습과 평가 로그 |

저장소 최상위에서 `model/make_four_results.py --baseline_root baselines`를 실행하면 이 폴더의 지표 요약과 예측 파일을 읽어
결과표를 만든다.

## 폴더 구성

세 비교모델 폴더는 `common/`, `train.py`, `eval.py`, `run_experiments.py`를 함께 쓰고, `model_def.py`, `model_info.py`,
`third_party/`에 모델별 코드가 있다. 코드 주석은 한국어다.
