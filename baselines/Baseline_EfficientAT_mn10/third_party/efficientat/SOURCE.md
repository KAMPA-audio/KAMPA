# Source

- Repository: https://github.com/fschmid56/EfficientAT (MIT License), commit a425fdce92572e602a1d5634799bd9f1f2efa806.
- Copied files: `models/mn/{model,block_types,utils,attention_pooling}.py`, `models/preprocess.py`, `helpers/utils.py`.
  They are unchanged except `helpers/utils.py`, which keeps only `NAME_TO_WIDTH`; the original opens
  `metadata/class_labels_indices.csv` by a relative path when it is imported (see the note at the top of the file).
  The folder keeps the original layout so that the imports `models.mn.*` and `helpers.utils` work, and the model
  code adds this folder to `sys.path`.
- Requires torchvision (`torchvision.ops.misc.ConvNormActivation`).
- Weights: `weights/mn10_as_mAP_471.pt` from
  https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt
- The model code repeats the computation of `AugmentMelSTFT` in `preprocess.py` with its built-in augmentation
  turned off (`return_complex=True`). `preprocess.py` is kept for reference.

## fmax = 15,000 Hz

The authors' fine-tuning script `ex_esc50.py` uses `--resample_rate 32000 --n_mels 128 --window_size 800
--hop_size 320 --n_fft 1024 --fmin 0 --fmax None --fmin_aug_range 10 --fmax_aug_range 2000`. With `fmax=None`,
`preprocess.py` (lines 17-19) sets fmax to `sr // 2 - fmax_aug_range // 2 = 16000 - 1000 = 15000`, and evaluation
mode uses this value as it is (lines 52-56). The model code therefore fixes fmax at 15,000 Hz.
