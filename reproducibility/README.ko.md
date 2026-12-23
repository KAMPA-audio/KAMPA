# 재현 기록

[English](README.md) | 한국어

이 폴더에는 교사 여덟 개와 학생의 학습 데이터를 같은 클립으로 다시 만드는 데 필요한 외부 데이터 목록, 선택 기록, 관문 보고서,
내려받기 도구가 있다. 오디오는 모음마다 원래 사이트에서 받고, 이 목록과 선택 기록, `../preprocessing/`의 스크립트로 자른다.
학생 클립마다의 원래 녹음과 SHA-256은 `../data/provenance_student.csv`에 있고, 교사 클립마다의 원래 녹음, 자른 위치,
SHA-256은 [KAMPA-binary-teachers](https://github.com/KAMPA-audio/KAMPA-binary-teachers)의 `B_T_<n>/data/provenance.csv`에 있다.

## 구성

| 경로 | 내용 |
|---|---|
| `external_sources/tools/` | 큰 압축 파일에서 HTTP range 요청으로 파일 하나씩만 꺼내는 도구. `fsd_range.py`(FSD50K 분할 zip), `bedavin_range.py`, `clotho_pick.py`(Clotho 7z), `dcase_t5_range.py`(DCASE2018 Task 5 평가 세트의 zip 파일 23개) |
| `external_sources/lists/` | 내려받을 파일 목록. FSD50K `split,id` 목록(`ids_*.txt`)과 SINS 평가 세트 파일 목록(`list_sins_eval.txt`) |
| `external_sources/selection/` | 선택 기록. SINS 평가 세트 구간 920개(`pick_eval.json`, 세션, 구간, 노드)와 외부 후보 목록(`external_metadata_candidates_20261022.csv`) |
| `external_sources/gate_reports/` | 품질과 내용 관문의 결과. 클립마다 출처 ID, 자른 시작점, 통과 여부, SHA-256이 있다. `gate_report.csv`, `gate_report_20261024.csv`, 내용 검사 임계값(`content_check*.json`) |

## 외부 데이터 폴더

`../preprocessing/gate_external_candidates.py --ext_root <folder>`는 `<folder>` 아래에 다음 구성을 가정한다. 도구는
`external_sources/`에 있으며 `<folder>`를 작업 위치로 두고 실행한다.

| 하위 폴더 | 내용 | 받는 방법 |
|---|---|---|
| `fsd50k_meta/` | FSD50K `FSD50K.metadata/`, `FSD50K.ground_truth/`, `FSD50K.doc/` | Zenodo record 4060432의 `FSD50K.metadata.zip`, `FSD50K.ground_truth.zip`, `FSD50K.doc.zip`을 푼다 |
| `fsd50k_audio/<id>.wav` | FSD50K 클립 | `tools/fsd_range.py lists/ids_*.txt fsd50k_audio`(목록에 있는 파일만 분할 zip에서 꺼낸다) |
| `clotho_meta/`, `clotho/audio/<split>/` | Clotho 2.1 메타데이터 CSV와 샤워 클립 21개 | Zenodo record 4783391의 `clotho_metadata_*.csv`와 `clotho_captions_*.csv`, 그리고 `tools/clotho_pick.py clotho`(`pip install py7zr` 필요) |
| `bedavin/<cls>__<id>.wav` | BeDAViN 샤워와 변기 녹음 10개 | `tools/bedavin_range.py bedavin` |
| `bbc_sfx/<id>.wav` | 샤워 BBC 효과음 6개 | BBC Sound Effects(RemArc) 사이트에서 ID로 받는다. ID는 `gate_external_candidates.py`의 `BBC_SHOWER`에 있다 |
| `snu_b36_50e/cd_wav/<folder><number>.wav` | SNU-B36-50E 의자 끄는 소리(폴더 027부터 035까지, 파일 450개) | Zenodo record 3257142를 풀고 `audio/027-035/*.m4a`를 ffmpeg로 모노 44.1 kHz PCM16 WAV로 바꾼다(예: `ffmpeg -i audio/027/027000.m4a -ac 1 -ar 44100 -c:a pcm_s16le cd_wav/027000.wav`) |
| `audioset_meta/class_labels_indices.csv` | AudioSet 라벨 527개의 이름(내용 검사용) | EfficientAT 저장소 메타데이터에 있는 같은 파일 |
| `dcase2018t5/` | DCASE2018 Task 5 평가 세트의 `meta.txt`와 `evaluation_setup/map.txt`, 위치 표 `eval_index.json`, 오디오 `eval_audio/` | 메타데이터는 Zenodo record 1964758의 `DCASE2018-task5-eval.meta.zip`, 위치 표는 `tools/dcase_t5_range.py index dcase2018t5/eval_index.json`, 오디오는 `tools/dcase_t5_range.py fetch dcase2018t5/eval_index.json lists/list_sins_eval.txt dcase2018t5/eval_audio` |
| `chime6_meta/`, `chime6_audio/` | CHiME-6 전사 JSON 파일과 dev S02, S09, eval S01, S21의 Kinect 배열 CH1 | OpenSLR 150의 `CHiME6_transcriptions.tar.gz`. 오디오는 압축 파일을 흘려 받으며 필요한 파일만 꺼낸다: `curl -sL <mirror>/resources/150/CHiME6_dev.tar.gz \| tar -xz -C chime6_audio --wildcards '*S02_U0?.CH1.wav' '*S09_U0?.CH1.wav'`(S01과 S21은 `CHiME6_eval.tar.gz`에서) |

SNU-B36-50E처럼 변환한 출처는 디코더 판에 따라 WAV 바이트가 조금 다를 수 있으므로, 마지막 확인은 아래 4단계의 오디오 해시
비교로 한다.

## 다시 만들기

1. 출처를 내려받는다. 외부 모음은 `lists/`의 목록을 `tools/`의 도구에 넘겨 받는다(예:
   `python tools/fsd_range.py lists/ids_human_nonspeech_all.txt fsd50k_audio`). AI Hub 데이터는 AI Hub 사이트에서 신청한다.
2. `../preprocessing/gate_external_candidates.py --tag <tag>`를 실행해 같은 후보에 같은 관문을 적용한다. 외부 데이터 폴더에
   없는 목록은 이 폴더에서 읽는다.
3. `../preprocessing/`의 재배치 스크립트(`resplit_teacher_positives.py`, `replace_house_background.py`,
   `reallocate_hard_negatives.py`, `rebuild_talking_m45.py`, `remove_child_speech.py`)와 증강, 목록 스크립트로 교사 데이터를
   만든다. 스크립트마다 머리말에 순서와 기대값이 있다.
4. `make_data_release.py`가 쓴 오디오 해시를 교사 저장소의 `data_release_*.json`과 비교한다.

## 관문 보고서와 말소리 클래스

`talking`(논문의 Speech)은 어른 말소리와 TV 소리다. `gate_reports/`의 보고서 두 개는 아이 말소리(`Child speech, kid speaking`,
`Babbling`)가 `talking`에 들어 있던 상태로 계산했고, `content_check_20261024.json`의 `talking` 임계값도 아이 말소리가 남아
있던 교사 검증, 시험 클립에서 나왔다. 지금의 `gate_external_candidates.py`는 이 두 라벨을 `others` 검사에만 쓰므로, 같은
후보로 다시 돌리면 `talking`의 임계값과 통과 여부가 저장된 보고서와 다르게 나올 수 있다. 교사의 `talking` 학습 클립(SINS 평가
세트의 TV와 대화, CHiME-6 어른 대화)은 저장된 선택 기록을 따른다. 아이 말소리 클립은 `../preprocessing/remove_child_speech.py`가
바꿨다.

## 출처 모음과 이용 조건

| 모음 | 이용 조건 | 재배포 |
|---|---|---|
| AI Hub 생활환경 소음(71296) | AI Hub 이용 정책과 약관. 승인받지 않은 제3자에게 접근, 제공, 배포할 수 없고, 국외 반출은 별도 협의가 필요하며, 이용할 때 한국지능정보사회진흥원(NIA) 사업의 결과임을 밝힌다 | 이용자가 각자 신청한다 |
| SINS(DCASE2018 Task 5 개발 세트, Zenodo 1247090) | CC BY-NC 4.0 | 비상업 용도, 저작자 표시 |
| SINS 평가 세트(DCASE2018 Task 5 평가, Zenodo 1964758) | CC BY-NC-ND 4.0 | 원본 파일만(자른 클립은 2차 저작물) |
| CHiME-6(OpenSLR 150) | CC BY-SA 4.0 | 같은 라이선스로 |
| CHiME-Home | CC BY-NC-SA 3.0 | 비상업 용도, 저작자 표시, 같은 라이선스로 |
| FSD50K(Zenodo 4060432) | 클립마다 CC0, CC BY, CC BY-NC, Sampling+ | 클립마다(관문 보고서의 license 열) |
| Clotho 2.1(Zenodo 4783391) | 클립마다 원래 Freesound 라이선스(메타데이터 CSV) | 클립마다 |
| BeDAViN(Zenodo 14486235) | CC BY 4.0 | 저작자 표시 |
| BBC Sound Effects(RemArc) | 개인, 교육, 연구 용도 | 이용자가 각자 사이트에서 받는다 |
| SNU-B36-50E(Zenodo 3257142) | GPL-3.0 | 같은 라이선스로 |
| ESC-50 | CC BY-NC 3.0 | 비상업 용도, 저작자 표시 |
| VOiCES | CC BY 4.0 | 저작자 표시 |
