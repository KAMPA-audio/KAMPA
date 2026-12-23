# Additional experiments (2026-11-14)

English | [한국어](README.ko.md)

This folder holds the code, notebooks and results of five additional experiments on the components and the
evaluation of KAMPA. Experiments 1 to 4 are 150 training runs on Google Colab (NVIDIA L4), which finished on
2026-11-16. Experiment 5 computes 95% confidence intervals from the test predictions of the main experiments.

| No. | Experiment | Notebook or code |
|---|---|---|
| 1 | 2 × 2 comparison that adds or removes the meta-classifier and the two-candidate loss | `notebooks/01_피드백1~3_추가실험.ipynb` |
| 2 | Distillation of the full teacher distribution (full-q) | `notebooks/01_피드백1~3_추가실험.ipynb` |
| 3 | Oracle with the teachers' training labels added, compared with a student trained on the labeled clips | `notebooks/01_피드백1~3_추가실험.ipynb` |
| 4 | Three splits drawn by source group, five training seeds, KAMPA and EfficientAT | `notebooks/02_피드백4_출처별_재분할검증.ipynb` |
| 5 | 95% confidence intervals from resampling the test source groups | `statistics/재계산_paired_statistics.py` |

File names and code comments are in Korean. Each notebook also has an English version,
`notebooks/01_feedback_1_to_3_additional_experiments.ipynb` and `notebooks/02_feedback_4_source_group_resplit.ipynb`,
whose code differs only in comments and messages.

## Contents

| Path | Content |
|---|---|
| `results/` | 11 tables and 4 figures of the 150 runs of experiments 1 to 4, hash-checked raw outputs, the code that builds the tables, a results review, and the two notebooks as they ran on Colab |
| `statistics/` | Confidence intervals of experiment 5, the 40 prediction CSVs, source groups and the code that recomputes them |
| `notebooks/` | Notebooks of experiments 1 to 4 in Korean and English, the bundled run code (`KAMPA_추가실험_실행코드.zip`) and the aggregation script (`KAMPA_결과집계.py`) |
| `src/` | Code bundled into the zip, with input and provenance metadata |
| `tests/` | Implementation checks |
| `tools/` | Notebook builder, package check, provenance metadata builder |
| `docs/실행방법.txt` | Steps for running the notebooks and the files to inspect |

## Conditions

- The fixed combination is an odds-based nine-class rule without training.
- Full-q distillation uses temperature T = 1. `soft_selected` keeps the selected clips and their weights, and
  `soft_all` uses every unlabeled clip with equal weight.
- The oracle adds the teachers' training labels, recovered from the clip provenance, to the training data. KAMPA has
  no access to these labels, so the oracle is a reference with extra supervision.
- The number of labeled clips N is 200 or 2,000. Experiments 1 to 3 have 90 runs and experiment 4 has 60.
- The stored teacher scores are reused, and only the meta-classifier is refitted on each labeled subset. Before
  training, the notebooks check the 4,860 input clips, the eight teachers, and the input versions recorded in the
  score CSV and JSON.

All conditions, controls included, are trained anew with this run code, and the comparisons use these runs. The first
cell of each notebook describes the conditions in detail.

## Running the notebooks

The notebooks expect the Drive layout of the experiments (`/content/drive/MyDrive/NewProject/codes/experiments/Mark5.3`,
with the bundled run code and the aggregation script in the same `notebooks/` folder), and compare the SHA-256 of these
two files and of the index files with the values written in the notebooks. `docs/실행방법.txt` lists the steps and the
files to inspect.

Results go to the sibling folder `KAMPA_feedback_20261114_v2/<environment hash>/<1_3 or 4>`, with a separate folder for
each hardware and library environment. Running again with the same settings resumes from the last saved epoch and skips
runs whose 11 output files all match their hashes. The run identifier includes the hash of the bundled .py files.

`notebooks/KAMPA_결과집계.py` aggregates the results and reports Accuracy, Macro Precision, Macro Recall and Macro F1
for each N. It keeps the number of test clips (`n_test`) apart from the number of labeled clips N, which the function
`aggregate` in `src/feedback_core.py` writes to the same column `n`.

## Input files

The audio read by the model and the original files can differ in WAV encoding and therefore in hash, and
`src/audio_inputs.csv` records both hashes. `unlabeled_1358.wav` is the version of the clip used in the main
experiments.

## Experiment 5

The intervals keep the five trained seed models fixed and resample the test source groups, so they describe the
uncertainty from the choice of test recordings within this dataset. The Drive locations of the EfficientAT prediction
files are in `statistics/EfficientAT_Drive_출처.json`. These predictions were matched to the runs of the main
experiments by input paths, run logs and prediction accuracy.

## Recomputing

From this folder:

```bash
python statistics/재계산_paired_statistics.py
python -m pytest -q tests
python tools/verify_package.py
```

These commands need Python 3.10 or later, compatible torch, torchaudio and torchvision, `src/requirements.txt`, pytest
and nbformat, and the provenance metadata builder also needs openpyxl. `tools/build_notebooks.py` writes a zip
identical to `src/` and the two Korean notebooks that pin its SHA-256. The notebook text was revised after this build
and the English notebooks were added at the same time, so a rebuild writes the earlier Korean text. After changing any
file of this folder, run `tools/verify_package.py --refresh` to rewrite `release_manifest.json`.
