# Data

This repository contains no audio. The recordings come from the third-party collections below; obtain them from the
original providers and rebuild the clips with the tools listed at the end of this page.

## Student collection (4,860 three-second, 16 kHz mono clips)

| Source | Clips | Original repository | License / terms |
|---|---:|---|---|
| AI Hub living-environment noise (dataset 71296) | 3,847 | <https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71296> | Provider usage policy and approval (<https://aihub.or.kr/intrcn/guid/usagepolicy.do>); request access from AI Hub |
| SINS / DCASE 2018 Task 5, development set | 520 | <https://zenodo.org/records/1247090> | CC BY-NC 4.0 |
| CHiME-Home | 287 | <https://archive.org/details/chime-home> | CC BY-NC-SA 3.0 |
| ESC-50 | 206 | <https://github.com/karolpiczak/ESC-50> | CC BY-NC 3.0 for the collection; keep the per-file Freesound attribution in its LICENSE |

Splits: 2,000 labeled training clips, 2,000 clips whose labels are withheld during training (unlabeled),
430 validation clips and 430 test clips.

The eight binary teachers, their data lists and the provenance of their clips are in
[KAMPA-binary-teachers](https://github.com/KAMPA-audio/KAMPA-binary-teachers). The candidate lists, gate reports and
download tools for their external collections are in [`reproducibility/`](../reproducibility/README.md).

## Files

| File | Content |
|---|---|
| `dataset_labeled.csv`, `dataset_unlabeled.csv`, `dataset_val.csv`, `dataset_test.csv` (repository root) | The index files the code reads: `path,label` (`path` only for unlabeled). |
| `dataset_eval_{boundary_B,far_heldout,zeroshot6}.csv` (repository root) | Additional evaluation sets used by the open-set and zero-shot scripts. |
| `data/data_provenance.xlsx` | The provenance workbook of all collections built for KAMPA and its teachers, described below. |
| `data/provenance_student.csv` | One row per student clip: `filename, source, recording, split, label, group, sha256`. `recording` is the original file ID in the source collection (for AI Hub, the AI Hub file name), `group` is the recording group used to keep splits apart, and `sha256` is the hash of the rebuilt clip. |

Paths in the index files start with the Colab location used for the experiments
(`/content/drive/MyDrive/NewProject/codes/experiments/KAMPA/`), and the training and evaluation code opens
them as written. Either keep the repository at that location on Google Colab, or rebuild the audio as
`<root>/data_labeled/<class>/<file>.wav`, `<root>/data_unlabeled/<file>.wav`, `<root>/data_val/...`,
`<root>/data_test/...` and run `python scripts/set_data_root.py --root <root>` (default root: this
repository) to rewrite the prefix in the index files.

### Class names

| Class | Paper name |
|---|---|
| `heavy_impact` | Heavy impact |
| `dragging` | Dragging |
| `construction` | Construction |
| `machine_noise` | Machine noise |
| `speech` | Speech (adult speech and TV) |
| `water_toilet` | Toilet flushing |
| `water_shower` | Shower sounds |
| `dog_bark` | Dog barking |
| `others` | Other sounds |

Audio folders, file names and stored experiment outputs use the earlier name `talking` for `speech`
(`data_labeled/talking/talking_train_001.wav`, `Prob_talking` columns); `model/class_names.py` maps it when such
files are read.

## Rebuilding the audio

1. Obtain the source collections listed above.
2. The scripts in `preprocessing/` cut and resample the clips (`mark5_slicer.py`, `esc50_slicer.py`,
   `rebuild_mark52_data.py`, `remove_child_speech.py`, `fix_audio_length.py`); `preprocessing/README_mark5.2_data.md`
   lists what each script does. These scripts were written for our local folder layout, so check
   the source paths at the top of each script before running it.
3. Check each rebuilt clip against `sha256` in `data/provenance_student.csv`.

`data/provenance_student.csv` identifies the original recording of every clip; the cut positions are chosen by the
scripts (for example the loudest 3 s window), so rebuild a clip with its script to obtain identical bytes.

The scripts were run on our folder layout and expect it: `mark5_slicer.py` reads the teacher folders as
`<parent>/Mark4.<n>` (the links made by `scripts/link_code_names.sh` of the teacher repository), while
`rebuild_mark52_data.py` reads them from `<parent>/Mark4_series/` together with the earlier data folder
`<parent>/Mark5`. Several scripts also read and update the provenance workbook at `<parent>/data_provenance.xlsx`; copy
`data/data_provenance.xlsx` there before running them (reading it needs `openpyxl`).

## Provenance workbook

`data/data_provenance.xlsx` (one sheet, 75,272 rows) records every clip of every collection built during the
experiments, including clips that were later replaced. `data/provenance_student.csv` and the teachers'
`provenance.csv` files are exports of its current rows.

| Column | Content |
|---|---|
| `mark_version` | Collection: `mark5.2` is the KAMPA student collection, `mark5.2_eval` the evaluation-only sets, `mark4.1`-`mark4.8` the eight teachers (B_T_1-B_T_8 in the teacher repository), and `mark5.0` the earlier student collection from which `mark5.2` was rebuilt |
| `removed_20260715` | Row status: `active` for the clips of the released collections; other values name the construction step that replaced the clip, with its date |
| `local_filename`, `assigned_split`, `target_class` | Clip file name, split and label |
| `source`, `source_type` | Source collection; `original` (cut from a recording) or `augmented` |
| `aihub_src_file`, `aihub_category`, `aihub_volume` | Original file, category and volume or session in the source collection. Despite their names, these columns are used for every collection (ESC-50 fold, SINS node or session, CHiME session, Freesound uploader for FSD50K and Clotho) |
| `fsd50k_fname`, `fsd50k_split`, `source_volume` | FSD50K clip ID and `dev`/`eval` split (the value `augmented` marks augmented rows) |
| `original_labels` | Labels the source collection gives the recording |
| `seg_start_sec`, `seg_end_sec` | Position of the 3 s cut in the original recording |
| `aug_method`, `aug_source_file`, `active_ratio` | Density augmentation (`densify` or `sparsify`), the clip it was made from, and the share of active signal |
| `sha256`, `size_bytes` | Hash and size of the clip file |
| `duration_sec` ... `max_silence_sec`, `validated_date` | Signal checks (filled for the rows checked by `preprocessing/validate_dataset.py`) |
| `download_date` | Date the source file was obtained |
| `mark52_note` | How the row was created: the construction step, the clip it replaced, and the license and URL of external clips |
