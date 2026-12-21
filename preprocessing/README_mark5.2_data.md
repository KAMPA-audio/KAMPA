# Preprocessing tools

Scripts that built and checked the student collection (nine classes, 4,860 clips), the evaluation-only sets and the
data of the eight teachers. The data were built in several steps, each followed by checks, and the header of every
script gives the inputs, the order of the step and the expected counts. Source paths are written for our folder
layout (see "Rebuilding the audio" in `data/README.md`); adjust them before running a script. Rebuilt clips are checked against the SHA-256 values in
`data/provenance_student.csv` (student) and in `data_release_*.json` of the teacher repository (teachers).

The class `speech` appears as `talking` in the scripts and in file names. Code comments are in Korean.

## Student collection and evaluation-only sets

| Script | Purpose |
|---|---|
| `mark5_slicer.py` | Cuts 3 s clips of the nine classes from AI Hub 71296, SINS and CHiME-Home |
| `esc50_slicer.py` | Cuts ESC-50 into 16 kHz mono 3 s clips and assigns the categories to the groups `far_train`, `far_heldout` and `near_analysis` |
| `rebuild_mark52_data.py` | Rebuilds `talking` (TV and human speech, half each) and `others` (home recordings and outdoor sounds), builds the evaluation-only sets (`data_eval/`) and the `others` clips shared by the eight teachers |
| `remove_child_speech.py` | Replaces the CHiME-Home child-speech clips of `talking` with adult-speech or TV chunks of the same session, and re-splits the validation and test sets of the `talking` teacher by session |
| `fix_audio_length.py` | Pads the clips of `data_source_*` to at least 3.0 s and writes the `data_*` folders |
| `generate_dataset_index_mark5.py` | Writes the student index files (`dataset_*.csv`) |
| `generate_eval_index.py` | Writes the three index files of the evaluation-only sets (`dataset_eval_*.csv`) |

## Teacher data

| Script | Purpose |
|---|---|
| `rebalance_expert_others.py` | Redraws the outdoor half of the shared teacher `others`, preferring AI Hub |
| `cross_reject_experts.py` | Rebuilds `others` so that each teacher sees the target sounds of the other teachers as `others` |
| `resplit_teacher_positives.py` | Re-splits the teachers' target clips so that teacher training data and student training data share no recording |
| `replace_house_background.py` | Replaces the home-recording part of the shared teacher `others` with recordings absent from the student data |
| `gate_external_candidates.py` | Applies the quality and content gate to external candidate clips for the teacher training sets (`reproducibility/`) |
| `reallocate_hard_negatives.py` | Gives more of the other-target share of each teacher's `others` to the classes it confuses |
| `rebuild_talking_m45.py` | Rebuilds the training set of the `talking` teacher from home recordings |
| `run_augment_all.sh` | Writes the augmented training clips of the eight teachers |
| `run_expert_index_all.sh` | Writes the index files of the eight teachers |
| `index_paths_to_drive.py` | Rewrites the path prefix in the teacher index files to the Colab location |
| `make_data_release.py` | Records the audio hashes of the checked teacher data in `data_release_*.json` |

## Corrections after checks

| Script | Purpose |
|---|---|
| `repair_after_audit.py` | Fixes the problems reported by `validate_dataset.py`, `audit_dataset.py` and `silence_audit.py` after a rebuild |
| `fix_split_symmetry.py` | Removes remaining source asymmetries between validation and test by replacing clips in place |
| `resplit_chime_others.py` | Moves CHiME-Home household `others` to the training side |
| `revert_b_test_sessions.py` | Moves CHiME-Home chunks of validation and test sessions back out of the training data |

## Checks

| Script | Purpose |
|---|---|
| `validate_dataset.py` | Checks length, RMS, peak, clipping and silence of every clip |
| `audit_dataset.py` | Checks recording overlap between splits and the source mix |
| `silence_audit.py` | Finds long silent stretches inside the 3 s clips |
| `verify_after_rebuild.sh` | Runs the checks after `rebuild_mark52_data.py` |
| `measure_teacher_confusion.py` | Measures, on teacher validation data, how often each teacher claims the target sound of another teacher (8 × 8) |
| `compare_expert_runs.py` | Puts the results of two training rounds of the eight teachers side by side |
| `import_teachers.py` | Copies the 16 segment-teacher checkpoints into `resources/` |
| `plot_audio.py` | Plots the waveform and mel spectrogram of a clip |
