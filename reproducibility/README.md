# Reproducibility records

English | [한국어](README.ko.md)

This folder holds the external-data lists, selections, gate reports and download tools needed to rebuild the
training data of the eight teachers and the student with the same clips. The audio is obtained from the original sites
of each collection and cut with these lists and selections and the scripts in `../preprocessing/`. The source
recording and SHA-256 of each student clip are in `../data/provenance_student.csv`, and the source recording, cut
position and SHA-256 of each teacher clip are in `B_T_<n>/data/provenance.csv` of [KAMPA-binary-teachers](https://github.com/KAMPA-audio/KAMPA-binary-teachers).

## Contents

| Path | Content |
|---|---|
| `external_sources/tools/` | Tools that extract single files from large archives over HTTP range requests: `fsd_range.py` (FSD50K split zip), `bedavin_range.py`, `clotho_pick.py` (Clotho 7z), `dcase_t5_range.py` (the 23 zip files of the DCASE2018 Task 5 evaluation set) |
| `external_sources/lists/` | Files to download: FSD50K `split,id` lists (`ids_*.txt`) and the SINS evaluation-set file list (`list_sins_eval.txt`) |
| `external_sources/selection/` | Selections: the 920 SINS evaluation-set segments (`pick_eval.json`: session, segment, node) and the external candidate list (`external_metadata_candidates_20261022.csv`) |
| `external_sources/gate_reports/` | Results of the quality and content gate, with the source ID, cut start, pass flag and SHA-256 of every clip: `gate_report.csv`, `gate_report_20261024.csv`, and the content-check thresholds (`content_check*.json`) |

## External data folder

`../preprocessing/gate_external_candidates.py --ext_root <folder>` expects the layout below under `<folder>`. Run the
tools from `external_sources/` with `<folder>` as the working location.

| Subfolder | Content | How to obtain |
|---|---|---|
| `fsd50k_meta/` | FSD50K `FSD50K.metadata/`, `FSD50K.ground_truth/`, `FSD50K.doc/` | Unpack `FSD50K.metadata.zip`, `FSD50K.ground_truth.zip` and `FSD50K.doc.zip` of Zenodo record 4060432 |
| `fsd50k_audio/<id>.wav` | FSD50K clips | `tools/fsd_range.py lists/ids_*.txt fsd50k_audio` (only the listed files, from the split zip) |
| `clotho_meta/`, `clotho/audio/<split>/` | Clotho 2.1 metadata CSVs and 21 shower clips | `clotho_metadata_*.csv` and `clotho_captions_*.csv` of Zenodo record 4783391; `tools/clotho_pick.py clotho` (needs `pip install py7zr`) |
| `bedavin/<cls>__<id>.wav` | 10 BeDAViN shower and toilet recordings | `tools/bedavin_range.py bedavin` |
| `bbc_sfx/<id>.wav` | 6 BBC sound effects of showers | Download from the BBC Sound Effects (RemArc) site by ID; the IDs are in `BBC_SHOWER` of `gate_external_candidates.py` |
| `snu_b36_50e/cd_wav/<folder><number>.wav` | SNU-B36-50E chair dragging (folders 027-035, 450 files) | Unpack Zenodo record 3257142 and convert `audio/027-035/*.m4a` to mono 44.1 kHz PCM16 WAV with ffmpeg (for example `ffmpeg -i audio/027/027000.m4a -ac 1 -ar 44100 -c:a pcm_s16le cd_wav/027000.wav`) |
| `audioset_meta/class_labels_indices.csv` | Names of the 527 AudioSet labels (content check) | The same file as in the EfficientAT repository metadata |
| `dcase2018t5/` | DCASE2018 Task 5 evaluation `meta.txt` and `evaluation_setup/map.txt`, location table `eval_index.json`, audio `eval_audio/` | Metadata: `DCASE2018-task5-eval.meta.zip` of Zenodo record 1964758; location table: `tools/dcase_t5_range.py index dcase2018t5/eval_index.json`; audio: `tools/dcase_t5_range.py fetch dcase2018t5/eval_index.json lists/list_sins_eval.txt dcase2018t5/eval_audio` |
| `chime6_meta/`, `chime6_audio/` | CHiME-6 transcription JSON files; Kinect array CH1 of dev S02 and S09 and eval S01 and S21 | `CHiME6_transcriptions.tar.gz` of OpenSLR 150; for the audio, stream the archive and extract only the needed files: `curl -sL <mirror>/resources/150/CHiME6_dev.tar.gz \| tar -xz -C chime6_audio --wildcards '*S02_U0?.CH1.wav' '*S09_U0?.CH1.wav'` (S01 and S21 from `CHiME6_eval.tar.gz`) |

Converted sources such as SNU-B36-50E can give slightly different WAV bytes with other decoder versions, so the final
check is the audio-hash comparison in step 4 below.

## Rebuilding

1. Download the sources. For the external collections, pass the lists in `lists/` to the tools in `tools/`
   (for example `python tools/fsd_range.py lists/ids_human_nonspeech_all.txt fsd50k_audio`). AI Hub data are
   requested on the AI Hub site.
2. Run `../preprocessing/gate_external_candidates.py --tag <tag>` to apply the same gate to the same candidates. Lists
   missing from the external data folder are read from this folder.
3. Build the teacher data with the reallocation scripts in `../preprocessing/` (`resplit_teacher_positives.py`,
   `replace_house_background.py`, `reallocate_hard_negatives.py`, `rebuild_talking_m45.py`, `remove_child_speech.py`)
   and the augmentation and index scripts. The header of each script gives its order and expected values.
4. Compare the audio hashes written by `make_data_release.py` with `data_release_*.json` of the teacher repository.

## Gate reports and the speech class

`talking` (Speech in the paper) covers adult speech and TV sound. The two reports in `gate_reports/` were computed
with child speech (`Child speech, kid speaking`, `Babbling`) inside `talking`, and the `talking` thresholds in
`content_check_20261024.json` come from teacher validation and test clips that still contained child speech. The
current `gate_external_candidates.py` uses these two labels in the `others` check only, so a new run on the same
candidates can give `talking` thresholds and pass flags that differ from the stored reports. The `talking` training
clips of the teachers (SINS evaluation-set TV and conversation, CHiME-6 adult conversation) follow the stored
selection. `../preprocessing/remove_child_speech.py` replaced the child-speech clips.

## Source collections and terms

| Collection | Terms | Redistribution |
|---|---|---|
| AI Hub living-environment noise (71296) | AI Hub usage policy and terms: no access, provision or distribution to unapproved third parties; transfer abroad needs a separate agreement; uses must state that the data are a result of a National Information Society Agency (NIA) project | Each user requests the data |
| SINS (DCASE2018 Task 5 development set, Zenodo 1247090) | CC BY-NC 4.0 | Non-commercial, with attribution |
| SINS evaluation set (DCASE2018 Task 5 evaluation, Zenodo 1964758) | CC BY-NC-ND 4.0 | Original files only (cut clips are derivatives) |
| CHiME-6 (OpenSLR 150) | CC BY-SA 4.0 | Under the same license |
| CHiME-Home | CC BY-NC-SA 3.0 | Non-commercial, with attribution, under the same license |
| FSD50K (Zenodo 4060432) | Per clip: CC0, CC BY, CC BY-NC or Sampling+ | Per clip (license column of the gate reports) |
| Clotho 2.1 (Zenodo 4783391) | Original Freesound license per clip (metadata CSV) | Per clip |
| BeDAViN (Zenodo 14486235) | CC BY 4.0 | With attribution |
| BBC Sound Effects (RemArc) | Personal, educational and research use | Each user downloads from the site |
| SNU-B36-50E (Zenodo 3257142) | GPL-3.0 | Under the same license |
| ESC-50 | CC BY-NC 3.0 | Non-commercial, with attribution |
| VOiCES | CC BY 4.0 | With attribution |
