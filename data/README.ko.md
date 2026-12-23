# 데이터

[English](README.md) | 한국어

저장소에는 오디오가 없다. 녹음은 아래 제3자 모음에서 왔으며, 원래 제공처에서 받은 뒤 이 문서 끝에 적은 도구로 클립을 다시
만든다.

## 학생 데이터(3초 길이의 16 kHz 모노 클립 4,860개)

| 출처 | 클립 | 원래 저장소 | 라이선스와 이용 조건 |
|---|---:|---|---|
| AI Hub 생활환경 소음(데이터셋 71296) | 3,847 | <https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71296> | 제공처의 이용 정책과 승인(<https://aihub.or.kr/intrcn/guid/usagepolicy.do>), AI Hub에 이용 신청 |
| SINS / DCASE 2018 Task 5, 개발 세트 | 520 | <https://zenodo.org/records/1247090> | CC BY-NC 4.0 |
| CHiME-Home | 287 | <https://archive.org/details/chime-home> | CC BY-NC-SA 3.0 |
| ESC-50 | 206 | <https://github.com/karolpiczak/ESC-50> | 모음 전체는 CC BY-NC 3.0, 파일별 Freesound 저작자 표시는 LICENSE에 있다 |

클립은 정답이 있는 학습 클립 2,000개, 학습하는 동안 라벨을 쓰지 않는 클립 2,000개(정답 없는 클립), 검증 클립 430개, 시험
클립 430개로 나뉜다.

이진 교사 여덟 개와 그 데이터 목록, 클립 출처는 [KAMPA-binary-teachers](https://github.com/KAMPA-audio/KAMPA-binary-teachers)에
있다. 교사의 외부 모음에 쓰인 후보 목록, 관문 보고서, 내려받기 도구는 [`reproducibility/`](../reproducibility/README.ko.md)에
있다.

## 파일

| 파일 | 내용 |
|---|---|
| `dataset_labeled.csv`, `dataset_unlabeled.csv`, `dataset_val.csv`, `dataset_test.csv`(저장소 최상위) | 코드가 읽는 목록 파일이며 열은 `path,label`이다(정답 없는 클립은 `path`만) |
| `dataset_eval_{boundary_B,far_heldout,zeroshot6}.csv`(저장소 최상위) | 열린 집합 평가와 zero-shot 평가 스크립트가 쓰는 추가 평가 세트 |
| `data/data_provenance.xlsx` | KAMPA와 교사를 위해 만든 모든 모음의 출처 엑셀이며 아래에 설명한다 |
| `data/provenance_student.csv` | 학생 클립마다 한 행이며 열은 `filename, source, recording, split, label, group, sha256`이다. `recording`은 원래 모음의 파일 ID(AI Hub는 AI Hub 파일 이름), `group`은 분할을 서로 떼어 두는 녹음 묶음, `sha256`은 다시 만든 클립의 해시다 |

목록 파일의 경로는 실험에 쓴 Colab 위치(`/content/drive/MyDrive/NewProject/codes/experiments/KAMPA/`)로 시작하고, 학습과
평가 코드는 이 경로를 적힌 그대로 연다. Google Colab에서는 저장소를 그 위치에 두면 된다. 다른 곳에서는 오디오를
`<root>/data_labeled/<class>/<file>.wav`, `<root>/data_unlabeled/<file>.wav`, `<root>/data_val/...`, `<root>/data_test/...`로
다시 만들고, `python scripts/set_data_root.py --root <root>`(기본 root는 이 저장소)를 실행해 목록 파일의 앞부분 경로를
바꾼다.

### 클래스 이름

| 클래스 | 논문의 이름 |
|---|---|
| `heavy_impact` | Heavy impact |
| `dragging` | Dragging |
| `construction` | Construction |
| `machine_noise` | Machine noise |
| `speech` | Speech(어른 말소리와 TV) |
| `water_toilet` | Toilet flushing |
| `water_shower` | Shower sounds |
| `dog_bark` | Dog barking |
| `others` | Other sounds |

오디오 폴더, 파일 이름, 저장된 실험 출력은 `speech`를 예전 이름인 `talking`으로 적고(`data_labeled/talking/talking_train_001.wav`,
`Prob_talking` 열), `model/class_names.py`가 이런 파일을 읽을 때 이름을 맞춘다.

## 오디오 다시 만들기

1. 위에 적은 출처 모음을 받는다.
2. `preprocessing/`의 스크립트(`mark5_slicer.py`, `esc50_slicer.py`, `rebuild_mark52_data.py`, `remove_child_speech.py`,
   `fix_audio_length.py`)로 클립을 자르고 표본화율을 바꾼다. 스크립트마다 하는 일은 `preprocessing/README_mark5.2_data.ko.md`에
   있다. 스크립트는 우리 로컬 폴더 구성에 맞춰 썼으므로, 실행하기 전에 스크립트 맨 위의 원본 경로를 확인한다.
3. 다시 만든 클립을 `data/provenance_student.csv`의 `sha256`과 대조한다.

`data/provenance_student.csv`에는 클립마다 원래 녹음이 적혀 있다. 자르는 위치는 스크립트가 정하므로(예를 들어 가장 큰
3초 창), 그 클립의 스크립트로 다시 만들면 바이트까지 같은 클립이 나온다.

스크립트는 우리 폴더 구성을 가정한다. `mark5_slicer.py`는 교사 폴더를 `<parent>/Mark4.<n>`(교사 저장소의
`scripts/link_code_names.sh`가 만드는 링크)으로 읽고, `rebuild_mark52_data.py`는 교사 폴더를 `<parent>/Mark4_series/`에서,
예전 데이터 폴더를 `<parent>/Mark5`에서 읽는다. 여러 스크립트가 `<parent>/data_provenance.xlsx`의 출처 엑셀도 읽고 고치므로,
실행하기 전에 `data/data_provenance.xlsx`를 그 위치에 복사한다(엑셀을 읽으려면 `openpyxl`이 필요하다).

## 출처 엑셀

`data/data_provenance.xlsx`(시트 하나, 75,272행)는 실험하는 동안 만든 모든 모음의 클립을 나중에 바뀐 클립까지 포함해 기록한다.
`data/provenance_student.csv`와 교사의 `provenance.csv` 파일은 이 엑셀의 현재 행을 내보낸 것이다.

| 열 | 내용 |
|---|---|
| `mark_version` | 모음. `mark5.2`는 KAMPA 학생 데이터, `mark5.2_eval`은 평가 전용 세트, `mark4.1`부터 `mark4.8`까지는 교사 여덟 개(교사 저장소의 B_T_1부터 B_T_8까지), `mark5.0`은 `mark5.2`를 다시 만들 때 바탕이 된 예전 학생 데이터다 |
| `removed_20260715` | 행의 상태. 공개한 모음의 클립은 `active`이고, 다른 값은 그 클립을 바꾼 구성 단계와 날짜를 적는다 |
| `local_filename`, `assigned_split`, `target_class` | 클립 파일 이름, 분할, 라벨 |
| `source`, `source_type` | 출처 모음과 `original`(녹음에서 자름) 또는 `augmented` |
| `aihub_src_file`, `aihub_category`, `aihub_volume` | 원래 모음의 원본 파일, 범주, 볼륨이나 세션. 이 열은 모든 모음에 쓴다(ESC-50 fold, SINS 노드나 세션, CHiME 세션, FSD50K와 Clotho의 Freesound 업로더) |
| `fsd50k_fname`, `fsd50k_split`, `source_volume` | FSD50K 클립 ID와 `dev` 또는 `eval` 분할(값 `augmented`는 증강한 행) |
| `original_labels` | 원래 모음이 그 녹음에 준 라벨 |
| `seg_start_sec`, `seg_end_sec` | 원래 녹음에서 3초를 자른 위치 |
| `aug_method`, `aug_source_file`, `active_ratio` | 밀도 증강(`densify` 또는 `sparsify`), 증강의 바탕이 된 클립, 신호가 있는 구간의 비율 |
| `sha256`, `size_bytes` | 클립 파일의 해시와 크기 |
| `duration_sec`부터 `max_silence_sec`까지, `validated_date` | 신호 검사 값이며, `preprocessing/validate_dataset.py`로 검사한 행에 채워져 있다 |
| `download_date` | 원본 파일을 받은 날짜 |
| `mark52_note` | 행이 생긴 경위로, 구성 단계, 바꾼 클립, 외부 클립의 라이선스와 URL을 적는다 |
