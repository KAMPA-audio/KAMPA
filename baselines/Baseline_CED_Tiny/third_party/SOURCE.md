# Source

- Model and remote code: https://huggingface.co/mispeech/ced-tiny (Apache-2.0), revision
  `ace276d29dd0bb3f3517b0fa8cf300738c409019`.
- `model_def.py` loads a copy of this snapshot from `weights/ced-tiny/` (`config.json`, `*_ced.py`,
  `model.safetensors`, `preprocessor_config.json`) when the folder exists, and otherwise downloads the same revision
  (`trust_remote_code=True`).
- Paper: Dinkel et al., "CED: Consistent Ensemble Distillation for Audio Tagging," ICASSP 2024.

## Snapshot file hashes (SHA-256, revision ace276d29dd0bb3f3517b0fa8cf300738c409019)

- `config.json`: 3a060c57c28b8138cf66bbab2c0dcab79f07c871b600f52a06f2652bf3cad2bd
- `model.safetensors`: 0e086f0cd62814c6def89001f3f25193f75955696f6975ef6800af31d00d6dd7
- `modeling_ced.py`: c8a8e8b865e4e3dcebffefb40215d6778bfa380ecea388f11806e33521a29327

`model_def.py` compares the mel and patch settings of the loaded configuration with the expected values and stops
when they differ.

## First run

The remote code `configuration_ced.py` downloads `class_labels_indices.csv` from the Hub repository
`topel/ConvNeXt-Tiny-AT` whenever it builds a configuration with 527 outputs. `from_pretrained` first builds the
configuration from `config.json` (527 outputs) and then sets the nine outputs, so the first run needs internet
access. The file then stays in the Hugging Face cache, and later runs work with `HF_HUB_OFFLINE=1`.

`trust_remote_code=True` executes the Python files of the model repository (`modeling_ced.py` and others). With the
local snapshot these are the files listed above; from the Hub they come from the pinned revision.
