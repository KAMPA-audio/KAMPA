# KAMPA: Knowledge Amalgamation with Meta-classifier-guided Pseudo-label Assignment

English | [한국어](README.ko.md)

KAMPA classifies residential and environmental sounds into nine classes when only a few new labels are available,
by reusing eight fixed binary teachers. This repository holds the code, the data lists and the released weights.

Su Jin Ahn, Haeng Woon Kim, Ji Su Park (manuscript in preparation)

## Method

1. Eight binary teachers (EfficientAT mn10, one per named sound) score every clip.
2. A meta-classifier fitted on the labeled clips turns the eight teacher scores into a nine-class distribution
   (`model/make_combiner_labels.py`).
3. Each selected unlabeled clip receives one pseudo-label or two candidate labels, weighted by confidence.
4. A single student, an EfficientAT mn10 backbone with a linear head, is trained on the labeled clips and these
   pseudo-labels (`model/train_mark5.py`). At inference only the student runs.

The nine classes are `heavy_impact`, `dragging`, `construction`, `machine_noise`, `speech`, `water_toilet`,
`water_shower`, `dog_bark` and `others`, and [`data/README.md`](data/README.md) describes them.

## Results

The table gives the mean ± standard deviation over seeds 1 to 5 on the test set of 430 clips. Predictions take the
argmax of the nine class probabilities. The comparison models are trained on the labeled clips, and KAMPA also uses
2,000 unlabeled clips.

| Labeled clips | Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|---|
| 200 | KAMPA | 0.9316 ± 0.0102 | 0.9341 ± 0.0096 | 0.9316 ± 0.0102 | 0.9314 ± 0.0098 |
| 200 | EfficientAT | 0.8628 ± 0.0188 | 0.8657 ± 0.0189 | 0.8628 ± 0.0188 | 0.8601 ± 0.0202 |
| 200 | CED-Tiny | 0.8577 ± 0.0125 | 0.8601 ± 0.0117 | 0.8577 ± 0.0124 | 0.8561 ± 0.0120 |
| 200 | PANNs | 0.8014 ± 0.0172 | 0.8047 ± 0.0113 | 0.8014 ± 0.0172 | 0.7932 ± 0.0210 |
| 2000 | KAMPA | 0.9679 ± 0.0010 | 0.9691 ± 0.0014 | 0.9680 ± 0.0010 | 0.9682 ± 0.0012 |
| 2000 | EfficientAT | 0.9642 ± 0.0039 | 0.9651 ± 0.0038 | 0.9643 ± 0.0039 | 0.9643 ± 0.0039 |
| 2000 | CED-Tiny | 0.9544 ± 0.0063 | 0.9558 ± 0.0057 | 0.9545 ± 0.0063 | 0.9545 ± 0.0065 |
| 2000 | PANNs | 0.9056 ± 0.0194 | 0.9098 ± 0.0174 | 0.9057 ± 0.0194 | 0.9040 ± 0.0222 |

[`results/four_results_test.md`](results/four_results_test.md) holds the four result tables of the paper, which
cover the label efficiency at 200, 500, 1,000 and 2,000 labels, the number of unlabeled clips, the comparison with
the other models and the gain of the amalgamation step. `scripts/reproduce_results.sh` rebuilds them from the stored
per-run outputs and checks that the rebuilt files are byte-identical to the stored ones.

```bash
bash scripts/reproduce_results.sh    # rebuilds results/four_results_* from results/runs/
```

## Repository layout

| Path | Content |
|---|---|
| `model/` | Training, evaluation, teacher scoring, meta-classifier, experiment runner, result tables |
| `vild/`, `shared_vild/`, `utils/` | Model, data parser and configuration code used by `model/` |
| `teacher_mn10/` | Training code of the binary mn10 teachers, whose data lists, provenance and stored results are in [KAMPA-binary-teachers](https://github.com/KAMPA-audio/KAMPA-binary-teachers) |
| `third_party/efficientat/` | EfficientAT mn10 model code (MIT License, see its LICENSE) |
| `preprocessing/` | Tools that cut, resample and check the audio clips |
| `reproducibility/` | Candidate lists, gate reports and download tools for the external teacher data |
| `dataset_*.csv`, `data/` | Index files read by the code, clip provenance including the full provenance workbook, and data access notes |
| `resources/` | Teacher manifests (the teacher weights are in the release) |
| `notebooks/` | Colab notebooks of the experiments in Korean and English (see Notebooks below) |
| `results/` | The four result tables and figures, and `results/runs/` with the per-run outputs they are built from |
| `experiments/additional_20261114/` | Additional experiments: component comparisons, full-distribution distillation, teacher-label oracle, source-group re-splits, paired confidence intervals |
| `baselines/` | Comparison models EfficientAT mn10, PANNs CNN6 and CED-Tiny |
| `tests/` | Implementation checks |
| `scripts/` | `download_weights.sh`, `reproduce_results.sh` |

## Setup

The code runs on Python 3.8. We pinned the package versions in `requirements.txt` for local CPU checks, and the
training ran on Google Colab with an NVIDIA L4 GPU.

```bash
python -m venv .venv
.venv/bin/python -m pip install -U pip wheel setuptools
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Weights

[Release v1.0.0](https://github.com/KAMPA-audio/KAMPA/releases/tag/v1.0.0) contains the 40 student checkpoints
behind the result tables (8 settings, seeds 1 to 5) and the 8 binary mn10 teachers.

```bash
bash scripts/download_weights.sh
```

The script places the students in `model/` and the teachers in `resources/`, downloads the EfficientAT mn10 AudioSet
weights (`weights/mn10_as_mAP_471.pt`, EfficientAT release v0.0.1) and checks the SHA-256 of each file.

## Data

The repository contains no audio. [`data/README.md`](data/README.md) lists the source collections with their
licenses, the provenance of each clip and the steps to rebuild the audio folders.

## Running the experiments

After rebuilding the audio and downloading the weights, run the steps below. The first command points the index
files at the audio when the repository is outside the Colab folder of the experiments
(`/content/drive/MyDrive/NewProject/codes/experiments/KAMPA`).

```bash
python scripts/set_data_root.py                                             # audio in <repo>/data_labeled, data_unlabeled, data_val, data_test
python model/make_teacher_scores.py --teacher_kind mn10                    # teacher score and feature caches in plots/
python model/make_combiner_labels.py --scores plots/teacher_scores_mn10.csv # meta-classifier pseudo-labels per label budget and seed
python model/label_freshness.py                                             # hash chain from teacher to scores to pseudo-labels
python model/run_experiments.py --mark_version mark5.2 --preset cmb --cmb_paper --seeds 1 2 3 4 5   # 40 student runs
python model/make_four_results.py --baseline_root baselines                 # the four result tables
```

`run_experiments.py` skips a run only when its checkpoint was trained on the current data lists and code, so this
command retrains the released checkpoints. To evaluate a released checkpoint, call `model/eval.py` with the flags of
its run. The example below evaluates the run with all labels, 2,000 unlabeled clips and seed 1.

```bash
python model/eval.py --split test --seed 1 --unlabeled_n 2000 --pseudo_source cmb \
    --linear_head --head_pretrained_hidden --hard_weight 1.0 --teacher_seg_mean --teacher_clean_view \
    --bg_weight 0 --student_raw_wave --joint_forward
```

On a CPU this command reproduces the stored test predictions of that run for the 430 test clips, with class
probabilities within 0.01 of the GPU run. The stored test predictions of the 20 runs with 2,000 unlabeled clips
(200, 500, 1,000 and 2,000 labels, seeds 1 to 5) are in `experiments/additional_20261114/statistics/원자료/KAMPA/`.
These files use the earlier name `talking` for `speech` (columns `Prob_talking`, label `talking`), and a new
evaluation writes `speech`. For the other checkpoints, each part of the file name stands for a flag. `_l200` means
`--labeled_n 200`, and a name without an `_l` part uses all 2,000 labels. `_u500` means `--unlabeled_n 500`.
`_pscmb` and `_psfix` mean `--pseudo_source cmb` and `fix`, and a name without a `_ps` part leaves the flag out.
`_s3` means `--seed 3`.

The comparison models run from their folders, with the repository root as the audio root.

```bash
cd baselines/Baseline_EfficientAT_mn10
python run_experiments.py --phase main --conds sup --labeled_ns 0 1000 500 200 --seeds 1 2 3 4 5 --data_root ../..   # 0 = all labels
```

## Notebooks

The notebooks in `notebooks/` are the Colab runbooks of the experiments. They expect the repository at
`/content/drive/MyDrive/NewProject/codes/experiments/KAMPA`, with the teacher repositories `Mark4.1` to `Mark4.8` and
the `Baseline_*` folders next to it, and they check file hashes before every step. The index files were rewritten on
2026-11-18 (paths and the class name `speech`), so the stored teacher scores, pseudo-labels and run outputs no
longer match them. Each notebook has an English version whose code differs only in comments and messages. The table
shows what each notebook does when it is run now.

| Notebook (English version) | What happens when it is run now |
|---|---|
| `1 교사 점수·채택 관문` (`1 Teacher scores and adoption gate`) | Imports the teachers and rebuilds the teacher score cache |
| `2 Mark5.3 본실험 40회` (`2 Mark5.3 main experiment 40 runs`) | Stops in cell 3 by design, because notebook 4 replaces it |
| `3 비교모델 60회` (`3 Comparison models 60 runs`) | Retrains all 60 comparison runs, and each run first deletes its old summary and prediction files |
| `4 Mark5.3 라벨 없음 0 5회·결과물 4개` (`4 Mark5.3 zero unlabeled 5 runs and four results`) | Stops in cell 5 with `[STALE]` before any training, because its pseudo-labels predate the new teacher scores |
| `5 비교모델 평가만 60회(argmax)` (`5 Comparison models evaluation only 60 runs (argmax)`) | Stops in cell 4, because the comparison runs would need retraining |

The notebooks in `experiments/additional_20261114/` record the additional experiments as they ran on the original
Drive layout, and each of them also has an English version. They pin the hashes of the index files of that time and stop when run against the current ones.

## Tests

```bash
python model/verify_release.py --source_only    # code files against source_manifest.json
```

After `scripts/download_weights.sh`, `python model/verify_release.py` checks the code, the index files and all
weights, and `python tests/verify_release_contract.py` checks the release contract. Both need the index files with
their original prefix, so run them before `scripts/set_data_root.py` or restore the files with `git checkout`. The
other scripts in `tests/` also need the audio, for example
`python tests/verify_single_classifier.py --source-root . --audio-root .`.

## License

The code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE).
`third_party/` and `baselines/*/third_party/` keep their own licenses, and the audio collections follow their
providers' terms (see `data/README.md`).

## Citation

[`CITATION.cff`](CITATION.cff) gives the citation.
