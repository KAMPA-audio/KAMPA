# 전처리 도구

[English](README_mark5.2_data.md) | 한국어

이 스크립트들이 학생 데이터(아홉 클래스, 클립 4,860개), 평가 전용 세트, 교사 여덟 개의 데이터를 만들고 검사했다. 데이터는
여러 단계로 만들었고 단계마다 검사를 거쳤으며, 스크립트마다 머리말에 입력, 단계의 순서, 기대하는 개수가 있다. 원본 경로는 우리
폴더 구성에 맞춰 썼으므로(`data/README.ko.md`의 오디오 다시 만들기 절 참고), 스크립트를 실행하기 전에 고친다. 다시 만든 클립은
`data/provenance_student.csv`(학생)와 교사 저장소의 `data_release_*.json`(교사)에 적힌 SHA-256 값과 대조한다.

스크립트와 파일 이름에서 `speech` 클래스는 `talking`으로 적혀 있다. 코드 주석은 한국어다.

## 학생 데이터와 평가 전용 세트

| 스크립트 | 하는 일 |
|---|---|
| `mark5_slicer.py` | AI Hub 71296, SINS, CHiME-Home에서 아홉 클래스의 3초 클립을 자른다 |
| `esc50_slicer.py` | ESC-50을 16 kHz 모노 3초 클립으로 자르고 범주를 `far_train`, `far_heldout`, `near_analysis` 묶음에 배정한다 |
| `rebuild_mark52_data.py` | `talking`(TV와 사람 말소리 절반씩)과 `others`(가정 녹음과 실외 소리)를 다시 만들고, 평가 전용 세트(`data_eval/`)와 교사 여덟 개가 함께 쓰는 `others` 클립을 만든다 |
| `remove_child_speech.py` | `talking`에 든 CHiME-Home 아이 말소리 클립을 같은 세션의 어른 말소리나 TV 조각으로 바꾸고, `talking` 교사의 검증과 시험 세트를 세션 단위로 다시 나눈다 |
| `fix_audio_length.py` | `data_source_*`의 클립을 3.0초 이상으로 채우고 `data_*` 폴더에 쓴다 |
| `generate_dataset_index_mark5.py` | 학생 목록 파일(`dataset_*.csv`)을 쓴다 |
| `generate_eval_index.py` | 평가 전용 세트의 목록 파일 세 개(`dataset_eval_*.csv`)를 쓴다 |

## 교사 데이터

| 스크립트 | 하는 일 |
|---|---|
| `rebalance_expert_others.py` | 교사가 함께 쓰는 `others`의 실외 절반을 AI Hub를 우선해 다시 뽑는다 |
| `cross_reject_experts.py` | 각 교사가 다른 교사의 대상 소리를 `others`로 보도록 `others`를 다시 만든다 |
| `resplit_teacher_positives.py` | 교사의 대상 클립을 다시 나눠 교사 학습 데이터와 학생 학습 데이터가 같은 녹음을 쓰지 않게 한다 |
| `replace_house_background.py` | 교사가 함께 쓰는 `others`의 가정 녹음 부분을 학생 데이터에 없는 녹음으로 바꾼다 |
| `gate_external_candidates.py` | 교사 학습 세트에 넣을 외부 후보 클립에 품질과 내용 관문을 적용한다(`reproducibility/`) |
| `reallocate_hard_negatives.py` | 각 교사의 `others` 가운데 다른 교사 대상의 몫을 그 교사가 헷갈리는 클래스에 더 준다 |
| `rebuild_talking_m45.py` | `talking` 교사의 학습 세트를 가정 녹음으로 다시 만든다 |
| `run_augment_all.sh` | 교사 여덟 개의 증강 학습 클립을 쓴다 |
| `run_expert_index_all.sh` | 교사 여덟 개의 목록 파일을 쓴다 |
| `index_paths_to_drive.py` | 교사 목록 파일의 앞부분 경로를 Colab 위치로 바꾼다 |
| `make_data_release.py` | 검사를 마친 교사 데이터의 오디오 해시를 `data_release_*.json`에 기록한다 |

## 검사 뒤의 수정

| 스크립트 | 하는 일 |
|---|---|
| `repair_after_audit.py` | 다시 만든 뒤 `validate_dataset.py`, `audit_dataset.py`, `silence_audit.py`가 알린 문제를 고친다 |
| `fix_split_symmetry.py` | 검증과 시험 사이에 남은 출처 비대칭을 그 자리의 클립을 바꿔 없앤다 |
| `resplit_chime_others.py` | CHiME-Home 생활 소리 `others`를 학습 쪽으로 옮긴다 |
| `revert_b_test_sessions.py` | 검증과 시험 세션의 CHiME-Home 조각을 학습 데이터에서 다시 뺀다 |

## 검사

| 스크립트 | 하는 일 |
|---|---|
| `validate_dataset.py` | 클립마다 길이, RMS, 피크, 클리핑, 조용한 구간을 검사한다 |
| `audit_dataset.py` | 분할 사이의 녹음 겹침과 출처 구성을 검사한다 |
| `silence_audit.py` | 3초 클립 안의 긴 조용한 구간을 찾는다 |
| `verify_after_rebuild.sh` | `rebuild_mark52_data.py` 뒤에 검사를 돌린다 |
| `measure_teacher_confusion.py` | 교사 검증 데이터에서 각 교사가 다른 교사의 대상 소리를 자기 소리로 판정하는 비율을 잰다(8 × 8) |
| `compare_expert_runs.py` | 교사 여덟 개의 두 학습 회차 결과를 나란히 놓는다 |
| `plot_audio.py` | 클립의 파형과 mel 스펙트로그램을 그린다 |
