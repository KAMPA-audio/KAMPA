# EfficientAT mn10 comparison model

English | [한국어](README.ko.md)

This folder fine-tunes EfficientAT mn10 on the labeled, validation and test clips used by KAMPA. EfficientAT mn10 (Schmid et al., ICASSP 2023) is a MobileNetV3 (width 1.0, 4.88M parameters) pre-trained on AudioSet. It takes 32 kHz audio with 128 mel bins, and the head is the authors' `get_model(num_classes=9)` MLP head.

## Training setup

We fine-tune all layers with Adam (learning rate 1e-4, weight decay 1e-4), batch size 16 and cross-entropy on the
labels. ReduceLROnPlateau (factor 0.5, patience 3) follows the validation loss, training stops after 10 epochs without
a lower validation loss or after 80 epochs, and the checkpoint with the lowest validation loss is evaluated.
SpecAugment applies two frequency masks (8/64 of the mel bins) and two time masks (16/101 of the frames).
Predictions take the argmax of the nine class probabilities (`DECISION_POLICY = "argmax_v1"` in
`common/others_rule.py`).

The model is trained with 200, 500, 1,000 and 2,000 labeled clips and seeds 1 to 5, 20 runs in total. The subsets of
labeled clips are drawn by `select_labeled_subset` in `common/data.py`.

## Pre-trained weights

`weights/mn10_as_mAP_471.pt`, EfficientAT release v0.0.1 (MIT License, 19.7 MB):

```bash
mkdir -p weights
curl -fL -o weights/mn10_as_mAP_471.pt https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt
```

`third_party/efficientat/` holds the model and preprocessing files of fschmid56/EfficientAT (MIT License, see its `SOURCE.md`). torchvision is required (`torchvision.ops.misc.ConvNormActivation`).

## Running

The index files `dataset_*.csv` hold the same splits as the index files in the repository root. The code first opens
each path as written and otherwise looks for the same trailing path (`data_labeled/<class>/<file>` and so on) under
`--data_root` (`common/paths.py`).

```bash
python run_experiments.py --phase main --conds sup --labeled_ns 0 1000 500 200 --seeds 1 2 3 4 5 --data_root ../..   # 0 = all 2,000 labeled clips
python make_argmax_summary.py                                                  # writes the test metrics per run to plots/argmax_summary_efficientat_mn10_sup_adam_test.csv
python train.py --cond sup --seed 1 --max_clips 16 --epochs 1                  # quick check (run name ends in _smoke)
```

`run_experiments.py` skips a run whose checkpoint, completion marker and metric summary are all present, so an
interrupted session continues with the same command. It stops when an audio file cannot be found.

## Outputs

Runs are named `efficientat_mn10_sup_adam[_l<labeled clips>]_s<seed>` 
with the naming rules in `common/naming.py`. A name without an `_l` part uses all 2,000 labeled clips.

| File | Content |
|---|---|
| `model/<run>.pth` | Checkpoint with the lowest validation loss |
| `plots/loss_history_<run>.csv` | Loss per epoch (completion marker) |
| `plots/performance_summary_<run>[_val].csv` | Test (validation) Accuracy, Macro Precision, Macro Recall, Macro F1 and other metrics |
| `plots/prediction_details_<run>.csv` | Prediction and class probabilities for every test clip |
| `logFiles/` | Training and evaluation logs |

`model/make_four_results.py --baseline_root baselines` in the repository root reads the metric summaries and
prediction files of this folder to build the result tables.

## Folder contents

The three comparison model folders share `common/`, `train.py`, `eval.py` and `run_experiments.py`, and
`model_def.py`, `model_info.py` and `third_party/` hold the model-specific code. The code comments are in Korean.
