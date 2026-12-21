# Source

- Repository: https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT License), commit
  d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4.
- Copied files, unchanged: `pytorch/models.py`, `pytorch/pytorch_utils.py`.
- Requires torchlibrosa (MIT License), which provides the STFT and log-mel layers used by `models.py`.
- Weights: `weights/Cnn6_mAP=0.343.pth` from https://zenodo.org/records/3987831/files/Cnn6_mAP=0.343.pth
- `../../model_def.py` connects the Cnn6 blocks in the same order and replaces the head with a nine-class linear
  layer.
