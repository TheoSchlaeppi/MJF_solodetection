# MJF_solodetection

CS-433 project: detect **when a solo starts and ends** in concert videos from the
Montreux Jazz Festival (1972–2024).

**Best result**: BiGRU on MERT + PANNs + video features, trained on the 76 dev videos plus 50 MJF videos found on
YouTube, semi-HMM decoding. **On the held-out test set** (20 videos, 35 solos, evaluated once at the end): **F1 of
solos with the right instrument 0.656** (window AP 0.901), see [Test set](#test-set-scriptsevaluatepy-run-once).
In cross-validation on the 76 dev videos (180 solos; decoding tuned on 4 folds and evaluated on the 5th), the same
model averages 0.613 ± 0.027 over 3 seeds.

**Data access**: the Montreux Jazz Festival videos are copyrighted and are not distributed with this repository. To
obtain them, contact EPFL's [Cultural Heritage & Innovation Center](https://www.epfl.ch/research/domains/centre-innovation-patrimoines-culturels/),
which runs the Montreux Jazz Digital Project. The videos are covered by an agreement (NDA) with the lab: they must be
requested from the lab, and we never share them. The pre-extracted features (MERT, PANNs and video features, about
3 GB) can be shared by us, once the lab has agreed: with them, the whole pipeline runs from training onwards,
without the feature extraction. The person-tracking cache (`features/pose/`, skeletons of everyone on screen) is never shared. What the repository does contain: the
annotations (`annotations/`), and the 50 public YouTube videos used for training, whose YouTube identifiers are part
of their keys (`YT_<id>`).

**Similar project**: have a look at the **Jazz Structure Dataset (JSD)** (Balke et al., TISMIR 2022,
[paper](https://doi.org/10.5334/tismir.131), [annotations and code](https://github.com/stefan-balke/jsd)): 340 jazz
recordings annotated with their structure, solos and solo instruments. Our boundary evaluation follows its method.

## Contents

1. [Reproduce the results](#reproduce-the-results) — every step, in order
2. [Overview](#overview)
3. [What we tested (summary)](#what-we-tested-summary)
4. [Data](#data) — locations, split, [annotation notes](#annotation-notes)
5. [Audio features](#audio--featuresaudio)
6. [Video features](#video--featuresvideo)
7. [Feature files](#outputs)
8. [Extraction commands](#commands)
9. [Reference extraction environment](#reference-extraction-environment)
10. [Repository structure](#structure)
11. [Known limitations](#known-limitations)
12. [Video feature processing](#video-feature-processing)
13. [BiGRU model — solos + instrument](#bigru-model--solos--instrument) — training, decoding, semi-HMM, metrics, baselines
    - [Test set](#test-set-scriptsevaluatepy-run-once)
    - [Two scores: strict and with the intro/solo rule](#two-scores-strict-and-with-the-introsolo-rule)
    - [Error diagnosis](#error-diagnosis-scriptsdiagnose_errorspy)
    - [Boundary accuracy](#boundary-accuracy-scriptsboundary_reportpy)
    - ["Boundaries" track (removed)](#boundaries-track-negative-code-removed)
    - [TCN track](#tcn-track-temporal-convolutions-instead-of-the-bigru)
    - [Removed experiments: Foote novelty, XGBoost judge, Demucs stems](#experiments-removed-from-the-code-foote-novelty-xgboost-judge-demucs-stems)
    - [Tracks never merged: video_rel, song-centred audio, musician identity](#tracks-never-merged-video_rel-song-centred-audio-musician-identity)
14. [Future work](#future-work) — video features not tested yet
15. [Authors](#authors) — who is behind each Git identity

## Reproduce the results

Every step, in order, with the commands used for the report. Run them from the repository folder; details are
in the sections linked at each step.

**0. Install** (Python 3.12, `ffmpeg` in the PATH; see [Reference extraction environment](#reference-extraction-environment)):

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e .
uv pip install --python .venv\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

**1. Point to the data.** The videos are not in the repository (see *Data access* above). Copy `.env.example` to
`.env` and set `MJF_DATA_ROOT` to the folder that holds `raw/video/` (see [Data](#data)). The annotations and the
split are versioned in `annotations/solos_timecodes_split.csv`; copy it to `$MJF_DATA_ROOT/raw/` (the feature
extraction lists the videos from there). If you received the feature cache from us instead of
the videos, unpack it into `data/features/` and skip step 2.

**2. Extract the features** (about 2 h on one GPU; videos already done are skipped; see [Commands](#commands)):

```powershell
.\scripts\extract_all.ps1
```

**3. Train the final model** (about 15 min per seed). `--modalities mert,panns,video` is required: the default
configuration also adds `panns_ctx`. The YouTube videos (split `train`) are always used for training, the test
set is never loaded, and the two decoders are tuned fold by fold at the end (`semihmm_report.json`):

```powershell
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --seed 1 --name bigru_mert_panns_video_yt_seed1
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --seed 2 --name bigru_mert_panns_video_yt_seed2
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --seed 3 --name bigru_mert_panns_video_yt_seed3
.venv\Scripts\python.exe scripts/compare_runs.py final="outputs/runs/bigru_mert_panns_video_yt_seed*"
```

**4. Baselines and error analysis** (validation only):

```powershell
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video --name logreg_mert_panns_video_v2
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video --context-s 16 --name logreg_ctx16_mert_panns_video_v2
.venv\Scripts\python.exe scripts/eval_semihmm.py --run outputs/runs/logreg_mert_panns_video_v2
.venv\Scripts\python.exe scripts/eval_semihmm.py --run outputs/runs/logreg_ctx16_mert_panns_video_v2
.venv\Scripts\python.exe scripts/diagnose_errors.py --run outputs/runs/bigru_mert_panns_video_yt_seed3
```

**5. Test set, once, at the end** (seed with the best validation score, semi-HMM; see [Test set](#test-set-scriptsevaluatepy-run-once)):

```powershell
.venv\Scripts\python.exe scripts/evaluate.py --run outputs/runs/bigru_mert_panns_video_yt_seed3 --decoder semi_hmm
```

**6. Use the model on a new video** (features computed on the fly; output: start, end, instrument, confidence):

```powershell
.venv\Scripts\python.exe scripts/predict.py --run outputs/runs/bigru_mert_panns_video_yt_seed3 --video "C:\path\to\concert.mp4"
```

Tests on synthetic data, without any video: `.venv\Scripts\python.exe -m pytest`.

## Overview

```
.mp4 video ─┬─ audio ─► MERT, PANNs (frozen) ─────────────┐                              ┌─► p(solo)
            │                                             ├─► 1 feature row / 0.5 s ─► BiGRU ─┤             ─► solos: start, end, instrument
            └─ image ─► YOLO-Pose + tracking + CLIP ──────┘      (same grid for all)            └─► p(instrument)
```

- **Frozen pre-trained extractors**: with ~200 annotated solos, training these large models would lead to
  overfitting. Their features are computed **once** and cached.
- **Common 0.5 s grid** (`features/windowing.py`): audio, video and labels have one row per window;
  window k covers `[k·0.5 ; (k+1)·0.5)` s.
- **Small temporal model** trained on these features, with *Modality Dropout* (learning to cope without a
  missing or unreliable modality, e.g. old blurry videos).

## What we tested (summary)

Main figure: **F1 of solos with the right instrument**, semi-HMM tuned on 4 folds and evaluated on the 5th ("fold by
fold"), 76 dev videos, 180 solos. **The same model retrained varies by ±0.02 to ±0.03** from one seed to another:
a smaller difference is inconclusive. Details are in the sections below.

Main only keeps the best model (BiGRU on `mert,panns,video`, semi-HMM decoding, YouTube videos in training), the
TCN (on par) and the two baselines. The code of every other experiment was removed; the "Where" column gives the commit that still has it
(`git show <commit>:<file>`, or `git switch --detach <commit>` to rerun it).

**Final model: BiGRU mert + panns + video + YouTube videos in training, semi-HMM, seed 3**
(`bigru_mert_panns_video_yt_seed3`). Validation, 3 seeds: semi-HMM **0.613 ± 0.027**, rules 0.606 ± 0.025, with the
intro/solo rule 0.630 ± 0.023, window AP 0.862 ± 0.004; seed 3: 0.643. **Test set: F1 inst 0.656** (window AP 0.901).

Most analyses below were made on the earlier reference run, **without** the YouTube videos (`bigru_mert_panns_video`):
F1 inst 0.635 (window AP 0.868); mean over 3 other seeds 0.607 ± 0.017 (rules 0.546, window AP 0.833).

| Experiment | Result | Verdict | Where |
|---|---|---|---|
| Logistic regression without a temporal model | 0.487 vs 0.585 for the BiGRU (old annotations) | reading time is useful | `train_baseline.py` |
| Semi-HMM decoding instead of the rules | +0.03 to +0.05 on 2 trainings | **kept** (default decoding) | `inference/semi_hmm.py` |
| `panns_ctx` modality (contrast to the song, voice) | 0.537 → 0.542 after re-decoding, below the base | not kept, code removed | `bcb9e4e` |
| Audio normalized per song (`--song-norm`) | 0.534 vs 0.585 | not kept, code removed | `bcb9e4e` |
| Model chosen on AP instead of the loss | AP 0.790 → 0.816 but F1 0.585 → 0.535 | not kept, code removed | `f315eaf` |
| Video removed at inference | without video: 0.635 → 0.585, drop in 5 folds out of 5 | video helps; two separate models: dropped | `4a0d398` |
| Intros: `pos` modality + 25 % of clips at the start, 3 seeds | 0.589 ± 0.004 (rules +0.02); intros taken 8.7 vs 8 on average | inconclusive, code removed | `bcb9e4e` |
| Intro/solo scoring rule (prediction at the start that touches no solo) | +0.02 (0.635 → 0.654) | **kept** as a 2nd score, next to the strict one | `evaluation/metrics.py` |
| **TCN** instead of the BiGRU, 3 seeds | 0.590 ± 0.025 (rules 0.572 vs 0.546), not more stable | on par, **kept as an option** | `--temporal tcn` |
| XGBoost judge: scoring whole candidate solos (see below) | 0.601 (BiGRU output) and 0.552 (+ features) vs 0.633 for the semi-HMM | negative, **code removed** | — |
| 50 MJF videos from YouTube (29 without a solo) added to train, 3 seeds | semi-HMM 0.613 ± 0.027 vs 0.607 ± 0.017 without; rules 0.606 ± 0.025 vs 0.546 ± 0.016 | **kept** in the final model (semi-HMM gain within seed noise) | `train` split of the CSV |
| Boundaries: center of short gaps kept + ×3 weight near solos (`--gap-weight`) | 0.581 → 0.578, merged solos 36 → 41, 1 seed | negative, **code removed** | — |
| Foote novelty as a chaining bonus in the semi-HMM (see below) | no gain over 4 runs (95 % CI around 0) | negative, **code removed** | — |
| `video_rel` modality (instrument on screen, relative), 3 seeds | 0.599 vs 0.602, less stable | negative, never merged | `685ce85` |
| Audio + deviation from the song (`mert_c`, `panns_c`) | linear probe AP 0.711 → 0.733, never trained with the BiGRU | not tested, never merged | `4a0d398` |
| Musician identity (`pid`, ArcFace + DINOv2) and boundary head | F1 0.574 → 0.545; 0 same-instrument pairs separated out of 15 | negative, never merged | `77a5eec` |
| Boundary accuracy at ± 3 s, JSD method (evaluation, not a model change) | starts 0.43 F1, ends 0.40; 40 % of annotated starts within ± 3 s | measurement **kept** | `boundary_report.py` |
| Demucs stem levels as a `stems` modality (see below) | 0.555 vs 0.491 and 0.601 without (2 trainings) | inconclusive, **code removed** | — |

**Remaining errors of the best model** (`diagnose_errors.py`): boundaries first (29 solos merged with a
neighbor, 14 badly split), then short solos (< 30 s: 15 found out of 51) and 23 solos the network does not hear.

## Data

No video and no feature is versioned; the annotations are, in `annotations/`. Two locations, resolved by `src/solodetection/utils/paths.py`:

```
$MJF_DATA_ROOT/                     RAW data, always OUTSIDE the repo
  raw/video/                        concert videos (.mp4)
  raw/audio/                        unusable .mp4.wav (AAC in a WAV container) → audio is read from the .mp4
  raw/solos_timecodes_split.csv     annotated solos + split (copy of annotations/solos_timecodes_split.csv)
  features/                         feature cache (if there is no copy in the repo)

MJF/data/features/                  local copy of the cache (optional, ignored by git)
  mert/MERT-v1-95M/  panns/Cnn14/  pose/  video/
```

**How the code finds the folders** (everyone picks their own layout, without touching the code):

| Function | Returns | Search order |
|---|---|---|
| `data_root()` | raw data | 1. environment variable `MJF_DATA_ROOT` · 2. line `MJF_DATA_ROOT=...` in `.env` (not versioned, see `.env.example`) · 3. `C:\MJF_DATA_ROOT` · 4. explicit error |
| `features_root()` | feature cache | 1. `MJF/data/features/` if it exists · 2. otherwise `data_root()/features` |
| `feature_file(dir, extractor, video)` | one feature file | `<dir>/<extractor>/<video name>.npz` |

- **Safeguard**: `data_root()` refuses a folder inside the repo, so that no video ends up on GitHub.
  Only the feature cache (derived, no image or sound) can be copied into `data/features/`.
- **With the local copy**, all the work on features (analysis, training,
  `extract_video_features.py --features-only`) happens inside the repo, without access to the videos.
  The videos are only needed for extraction.

**Split** (`scripts/make_splits.ps1`, seed 42, reference copy in `annotations/`):
20 **test** videos, never used during development, + 5 cross-validation **folds**
(15-17 videos each). Current content of `annotations/solos_timecodes_split.csv`:

| `split` | Videos | Solos | Use |
|---|---|---|---|
| `dev` | 76 | 180 | 5 folds: training and validation |
| `test` | 20 | 35 | final evaluation only |
| `train` | 50 (29 without a solo) | 42 | MJF videos found on YouTube, always in train, never in validation |
| `exclu` | 3 | 5 | set aside (see below) |

Choices:
- split **by `recording_key`**: all rows (solos) of a video stay in the same group. The goal was to keep a whole
  concert together, so that the model cannot recognize the venue or the musician instead of the solo, but
  `recording_key` identifies a song, not a concert. Checked on the 149 videos: no song appears in two parts;
  2 concerts straddle two parts (Dexter Gordon and Hampton Hawes Trio 1973: one song in dev fold 2, one in test,
  2 of the 35 test solos; Lonnie Liston Smith 1983: songs in dev folds 1 and 3), and 4 artists come back in
  different years (Santana 1996 test / 2004 dev; Deep Purple, Van Morrison, B.B. King). Expected effect: small.
  The split was not redone, since that would erase the annotation fixes and change every result;
- stratified by **period** (1970-89, 1990-99, 2000-09, 2010+) and balanced in number and duration of solos;
- no genre: it is not in the CSV.

**Annotation fixes (December 2026)**, made by hand in `annotations/solos_timecodes_split.csv`, dev
only (76 videos, 176 solos). `solos_timecodes.csv` keeps the original annotations: **do not rerun
`make_splits.ps1`**, it would erase these fixes and change the folds.
- **6 solos added**, 1 end fixed (piano in "St. James Infirmary"), with a comment in the CSV. Bias to
  keep in mind: only passages where the model saw a solo were listened to again, by a single person, which
  slightly favors the model.
- **3 videos set aside** (`split` = `exclu`): Gary Clark Jr. "Catfish Blues" and "Our Love" (solos annotated past the end
  of the file), Michael White Quartet (start and end of the solos impossible to decide by ear).

The scores in this README predate these fixes, unless stated otherwise; the final model, its validation scores and
the test results use the fixed annotations.

**Possible extra data**: NPR Music Tiny Desk concerts, full of short solos inside songs (soul, R&B, funk), could be
an interesting source of training data for the solos the model misses most.

`configs/default.yaml → split.val_fold` chooses the validation fold (`null` = all of dev in train).

Training, baselines, decoding and evaluation read `annotations/solos_timecodes_split.csv` in the repository
directly. The feature extraction lists the videos from `$MJF_DATA_ROOT/raw/solos_timecodes_split.csv`
(`data.annotations_csv`): after editing the CSV in `annotations/`, copy it to `raw/`.

### Annotation notes

- **A solo that starts at 0:00 is not necessarily an intro.** The videos are excerpts cut from whole concerts, so a
  video can simply start at the beginning of a solo. 17 rows start at `00:00:00:00`; the 5 that looked most like
  intros were listened to and are real solos (T-Bone Walker, Charles Brown, James Carter, B.B. King *Jam Session*,
  Bob James *Geste Humain*). Only listening can decide, not the position.
- **A solo that lasts the whole song** (a "Drum Solo", a pianist alone from start to end) is a solo: the row is kept.
- **A video without a solo** is a normal case the model must learn: one row with empty `recording_tc_in` /
  `recording_tc_out` (supported by `load_recordings()`). Removing the only solo of a video must not remove the video.
- **Earlier fixes found while listening** (dev): + clarinet in Teddy Wilson *After You've Gone* (4:02 → 4:41);
  Al Mouzon *Earth*: soprano sax end moved from 9:55 to 10:53, + keyboard (11:12 → 14:44), + sax (18:34 → 19:38);
  + keyboard in Lonnie Liston Smith *Aquarian Cycle* (4:15 → 5:57).
- **Still to listen to**: 12 solos annotated at `00:00:00:00` and 7 that start within the first 15 s (Don Burrows,
  Ray Bryant, Al Mouzon, Art Ensemble of Chicago, Nina Simone, Santana, Phil Collins, Lenny Kravitz, Alice Cooper,
  Hiromi, Bugge Wesseltoft, Jacob Collier; B.B. King *The Thrill Is Gone*, Deep Purple, Teddy Wilson, Youssou N'Dour,
  Dr. John, Nguyen Lê, Santana medley). For each: solo (keep), intro (remove; "no solo" row if it was the only one)
  or new timecodes. **6 of them are in the test set**: changing the test makes earlier scores incomparable, so
  decide once, before the final evaluation.

## Audio — `features/audio/`

Audio is decoded directly from the .mp4 files with ffmpeg (`io.py`).

| Extractor | Output per 0.5 s window | What it captures |
|---|---|---|
| **MERT** v1-95M (`mert.py`) | `emb`: (13 layers, 768) | music-specific model: timbre, playing, style |
| **PANNs** Cnn14 (`panns.py`) | `probs`: 527 AudioSet classes, `emb`: 2048 | which instruments are playing, singing, applause |

Choices:
- **MERT**: **all layers** are kept, the best one is chosen during training (intermediate layers are
  often the most useful for music). Model version pinned (`mert_revision`) for
  reproducibility. Audio processed in 10 s chunks with 2.5 s of context on each side.
- **PANNs**: each window is seen with **2 s of context** (`panns_context_s`), because Cnn14 was trained
  on 10 s clips. Its instrument classes can be cross-checked with the instruments seen in
  the image.

## Video — `features/video/`

A single pass over the video (`pose_tracking.py`), at ~10 frames/s:
1. **YOLO-Pose** (`yolo11n-pose`): people + 17 body keypoints.
2. **Tracking** with ByteTrack (or BoT-SORT): a stable ID per person within a shot.
3. **Cuts**: color histogram difference; the tracker is reset at each cut.
4. *(option `--instruments`)* **CLIP** on the main person, ~2 times/s: "what is this musician playing?".

Then `video_features.py` produces **24 raw features** (not normalized) per 0.5 s window:

| Group | Features |
|---|---|
| Framing (7) | `person_present`, `n_persons`, `main_area`, `main_dominance`, `cut_in_window`, `zoom_rate`, `main_id_stable` |
| Kinematics (7) | `main_wrist_speed`, `motion_share_top`, `wrist_speed_max`, `main_wrists_raised`, `n_moving_persons`, `main_hands_near_face`, `main_wrist_asym` |
| Reliability (3) | `main_kpt_conf`, `motion_valid`, `main_track_age` |
| Instruments (7) | `main_person_has_inst`, `inst_saxophone`, `inst_cuivres`, `inst_guitare`, `inst_basse`, `inst_claviers`, `inst_batterie` |

Choices:
- **Main person** = the largest person with visible shoulders, ignoring the audience's heads
  at the bottom of the image: in concerts, the director films the soloist in close-up.
- **Speeds relative to the body** (wrist − shoulder midpoint, ÷ body size): a camera pan or
  zoom does not create fake motion, and close-up / wide shot share the same scale. Body size
  = max(shoulder width, 0.8 × torso, 1.6 × head): shoulder width alone collapses in profile and
  made the speeds explode (fixed in `features/video_v2/`).
- **Never a speed across a cut**, keypoints smoothed over 3 frames, unreliable keypoints ignored.
- **Detection threshold of 0.1 for tracking**: ByteTrack uses weak detections to keep
  IDs (with 0.25, IDs switched in the middle of a shot).
- **CLIP on the whole musician rather than YOLO-World**: YOLO-World confused flute and guitar, sampler and
  piano; CLIP judges posture + instrument. No "instrument size" (a drum kit is always
  bigger than a sax, it would be misleading).
- **Removed** because misleading: `time_since_cut` (mostly encodes the era: long shots in the 70s) and
  torso speed (ambiguous).

## Outputs

Same convention for all extractors: `features/<extractor>/<video name>.npz`, written by
`features/store.py` (arrays + JSON metadata: `source`, `recording_key`, `window_s`...).

| Folder | Content |
|---|---|
| `features/mert/MERT-v1-95M/` | `emb` (windows, 13, 768) |
| `features/panns/Cnn14/` | `probs` (windows, 527), `emb` (windows, 2048) |
| `features/pose/` | raw tracked skeletons (slow to compute, reused) |
| `features/video/` | `X` (windows, 24) + `feature_names` in the metadata |

Audio and video can differ by one or two windows at the end of a video: cut to the shorter one when
loading.

## Commands

```powershell
pip install -r requirements.txt          # + ffmpeg in the PATH for audio

python scripts/extract_audio_features.py --extractor mert  --limit 1
python scripts/extract_audio_features.py --extractor panns --limit 1
python scripts/extract_video_features.py --instruments --limit 1
python scripts/extract_video_features.py --features-only           # recompute the 24 features without YOLO
python scripts/extract_video_features.py --instruments --split test --device mps   # test videos only, Apple GPU

pytest                                                              # tests on synthetic data
```

Without `--limit`, the whole dataset is processed; a video already done is skipped (`--overwrite` to redo it).

The 3 extractions (MERT, PANNs, video on GPU) can run in parallel with a single script; the output
of each goes to `outputs/logs/<name>.log` (tqdm progress in `<name>.err.log`):

```powershell
.\scripts\extract_all.ps1 -Limit 1      # test on 1 video
.\scripts\extract_all.ps1               # whole dataset; options: -Overwrite, -Device cpu
```

## Reference extraction environment

The features shared in the team (`features/` in `$MJF_DATA_ROOT`) were computed on 29.11.2026
on this machine, with `scripts/extract_all.ps1` (the 3 extractions in parallel):

| Hardware / system | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D (8 cores) |
| RAM | 32 GB |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB (Blackwell), driver 610.88 |
| OS | Windows 11 Home 10.0.26200 |
| ffmpeg | 9.1 (gyan.dev build, `winget install Gyan.FFmpeg`) |

| Software | Version |
|---|---|
| Python | 3.12.13 (venv `.venv` created with uv 0.11.14) |
| torch / torchaudio / torchvision | 2.11.0+cu128 / 2.11.0+cu128 / 0.26.0+cu128 (CUDA 12.8, cuDNN 9.19) |
| transformers | 4.57.6 |
| ultralytics | 8.4.220 |
| numpy / scipy | 2.5.5 / 1.18.1 |
| librosa / nnAudio | 1.0.1 / 0.3.4 |
| opencv-python / lap | 5.1.0 / 0.5.14 |

| Model | Version |
|---|---|
| MERT | `m-a-p/MERT-v1-95M`, revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` |
| PANNs | `Cnn14_mAP=0.431.pth` (Zenodo 3987831) |
| YOLO-Pose | `yolo11n-pose.pt`, imgsz 640, 10 fps, ByteTrack tracker (`configs/trackers/bytetrack_mjf.yaml`) |
| CLIP | `ViT-B/32` (ultralytics/CLIP) |

**Compute time** (99 songs, 12.0 h of audio, 7.4 min on average):

| Extraction | Duration | Detail |
|---|---|---|
| PANNs | ~2 min | GPU |
| MERT | ~30 min | GPU, 10 s chunks |
| Video (YOLO-Pose + tracking + CLIP) | ~2 h 08 | 78 s per song on average (15 s to 3 min 20), 72 fps on average (25 to 102) |
| **Total (in parallel)** | **~2 h 10** | video sets the duration |

Cache size: MERT ~1.67 GB, PANNs ~0.43 GB, pose ~0.2 GB, video a few MB (~2.2 GB in total).

**Installing PyTorch with CUDA** (a Blackwell / RTX 50xx card requires CUDA ≥ 12.8; a plain `pip install torch`
installs the CPU version). ultralytics pulls `torchvision` from PyPI, which can replace CUDA torch with
the CPU version: reinstall the three packages together at the end.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e .
uv pip install --python .venv\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Structure

```
configs/              default.yaml, trackers/ (ByteTrack, BoT-SORT)
scripts/
  extract_*.py        feature extraction (extract_all.ps1 = all 3 in parallel)
  train.py            BiGRU / TCN, 1 fold or 5 folds        train_baseline.py   logistic regression
  retune.py           re-choose the rule decoding           eval_semihmm.py     tune + score the semi-HMM
  diagnose_errors.py  one cause per solo                    compare_runs.py     compare groups of seeds
  boundary_report.py  start / end accuracy (JSD method)
  predict.py          solos of a new video                  evaluate.py         test set (once, at the end)
  plot_results.py     result figures                        make_splits.ps1     original split (do not rerun)
src/solodetection/
  data/               annotations, splits, dataset (sequences for the model), instruments (7 families), labels
  features/
    windowing.py      0.5 s grid      store.py   .npz read/write
    audio/            io (ffmpeg), MERT, PANNs
    video/            pose_tracking, framing, kinematics, instruments, video_features, processing
  models/             projection, modality_dropout, temporal (BiGRU / TCN), fusion (SoloDetector, 2 heads)
  training/           training loop, checkpoints
  inference/          rule decoding (postprocess), semi_hmm, ensemble of the folds (predictor), extraction for a new video
  evaluation/         metrics (windows, segments, instrument, intro/solo rule), boundaries, report
  baselines/          zero-shot instrument (PANNs + CLIP), logistic regression without a temporal model
  utils/              paths ($MJF_DATA_ROOT), config
annotations/          solos_timecodes.csv (original), solos_timecodes_split.csv (split + hand fixes)
reports/              digital_ethics_canvas.pdf (ethical risk assessment)
tests/                tests on synthetic data
```

## Known limitations

- Video features are **weak taken one at a time** (solo / non-solo AUC on fold 0's train: 0.45 to 0.66;
  best: `main_person_has_inst`). Context helps (0.66 → 0.75 with a 16 s moving average),
  per-video normalization hurts. Motion is an inverted signal (less motion during solos).
- Old videos (low resolution): body keypoints and instruments are less reliable; the reliability
  features signal this to the model.
- The director often cuts to the soloist 1-3 s late: the bidirectional BiGRU has to compensate for it.

**Ethical risks**: assessed with the EPFL Digital Ethics Canvas, filled in for this project in
[`reports/digital_ethics_canvas.pdf`](reports/digital_ethics_canvas.pdf). Main risk: privacy. Pose tracking follows
every visible person, audience included, and the musician-identity track (archived, not in main) computed face
embeddings. The final model only uses aggregated statistics per 0.5 s window, with no face or identity.

## Video feature processing

Audio carries most of the signal; video is a support. It is therefore kept **simple and clean**:
`features/video/processing.py`, applied by `train.py` when loading each fold's data.

**What the processing does** (thresholds, means and standard deviations are learned on **train only**,
then applied as is to validation and test):

| Step | Why |
|---|---|
| Remove `zoom_rate`, `main_id_stable` | no signal (AUC 0.50 in every version). Easy to put back if an ablation with the BiGRU shows they help in sequence |
| Unknown speed (`motion_valid = 0`) → missing value | "no info" ≠ "still"; a missing value becomes the train mean |
| Speeds: clipped at the 99th percentile then log(1 + x); counts: log(1 + x) | very spread distributions; a GRU saturates with large values |
| Context: centered moving averages over **4 s and 16 s** of 8 features (`has_inst`, `main_area`, `dominance`, sax, brass, `n_persons`, `n_moving_persons`, speed) | a solo lasts ~1 min: the trend matters more than the instant. Computed on the whole video, they also give context beyond the 60 s clips seen in training |
| Normalization: mean 0, standard deviation 1 | comparable scales; `cut_in_window` stays 0/1 |
| ~~Per-video normalization~~ | tested: removes useful information (mean AUC drops), dropped |

**Labels** (`data/labels.py`): a window is 1 if its center is inside a solo. The loss ignores ±1 s around
each solo start and end (`mask`), because the annotated timecodes are approximate.

**Output**: computed in memory when loading (`data/dataset.py`), nothing is written to disk: the `video` modality
has **38** columns per window (22 base + 16 context). The fitted processor is saved with each fold's model, so
`predict.py` / `evaluate.py` apply exactly the same transformation.

**Feature check** (not a model result: AUC of each column alone, computed on fold 0's
train): best columns `main_person_has_inst_ctx16s` **0.75**,
`main_area_ctx16s` 0.61, `main_dominance_ctx16s` 0.59. Speeds drop to ~0.50 once missing values
are handled: their "inverted" signal came mostly from windows without a speed, information that
`motion_valid` keeps. Reminder: AUC looks at one column and one window at a time; only the ablation with the
model will tell what really helps.

**Ablations** (on validation):

| Test | Question | Status |
|---|---|---|
| Video only / audio only / both | what video really adds on top of audio | done: removing video at inference drops F1 0.635 → 0.585, in 5 folds out of 5 |
| 38 columns vs 22 base | the BiGRU already sees neighboring instants: does the 4 s / 16 s context still help it? | not done |
| Put back `zoom_rate`, `main_id_stable` | do they help in sequence, even with an AUC of 0.50 alone? | not done |

Precautions against overfitting (~60 dev videos per training fold, + the YouTube videos): early stopping when
validation no longer improves, dropout + Modality Dropout, small model.

## BiGRU model — solos + instrument

**Goal**: for a concert video, the list of solos with their start, end and instrument family.

```powershell
.venv\Scripts\python.exe scripts/train.py                       # 1 fold (split.val_fold), to iterate quickly
.venv\Scripts\python.exe scripts/train.py --folds all           # 5 folds: cross-validation figures + final model
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns --name audio_only   # ablation
.venv\Scripts\python.exe scripts/retune.py --run outputs/runs/bigru_mert_panns_video   # re-choose the decoding without retraining
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video                 # baseline: each window alone
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video --context-s 16  # baseline + ±8 s mean
.venv\Scripts\python.exe scripts/predict.py --run outputs/runs/bigru_mert_panns_video --video "C:\...\concert.mp4"
.venv\Scripts\python.exe scripts/evaluate.py --run outputs/runs/bigru_mert_panns_video   # TEST: only once, at the end
```

`train.py` reads the features from the cache (`video_v2` for video, configurable in `data.video_features`); it never
loads the test set. `predict.py` accepts any .mp4 (features computed in `outputs/predict_cache/`)
or the name of a dataset video, and writes `outputs/predictions/<video>.json` / `.csv`.

**Model** (`models/fusion.py`, ~360,000 parameters):

| Component | Choice | Why |
|---|---|---|
| MERT | **learned** weighted mean of the 13 layers (each layer normalized) | the best layer is not known in advance; the learned weights are in `report.json` |
| Projections | one per modality, LayerNorm → Linear → 64 values | comparable scales, no statistics to compute for audio |
| Modality Dropout | each modality masked with p = 0.3 per clip (at least one kept) | robustness to blurry videos; allows predicting without video |
| BiGRU | 2 layers, 64 per direction, "packed" sequences | sees before and after each instant; padding does not distort the backward direction. Alternative: TCN, `--temporal tcn` (see "TCN track" below) |
| 2 heads | p(solo) per window + p(instrument) per window | the instrument head only learns on solo windows: "if it is a solo, which one?" |

**`panns_ctx` modality (not kept, code removed: `features/audio/context.py` in `bcb9e4e`)**: 21 values computed at load
time from the cached PANNs probs, no re-extraction. Added after analyzing the errors of the 1st run. The missed solos were almost
always the same (67 in common between two runs, 36 expected by chance), and the false positives were often
sung passages. It gives the model:
- the **contrast to the song**: each instrument family compared with its usual level over the whole video
  (z-score clipped at ±5). The BiGRU, trained on 2 min clips, does not know this level. The family that
  stands out the most, smoothed over 16 s, has a solo / non-solo AUC of **0.765** on its own;
- the **voice**: PANNs probabilities of singing and speech. "Singing" alone has an AUC of **0.78** (inverted).

Strong on its own, but the BiGRU did not gain from it (0.537 → 0.542 after re-decoding vs 0.585 for the base): it
already reads most of this from the PANNs embedding over 2 min.

**Instrument**: 7 families (`data/instruments.py`): guitar, saxophone, keyboards (piano, synth, organ), brass,
bass (including double bass), drums (including percussion), other (flute, violin, clarinet, harmonica). With 4 flutes or
2 clarinets, finer classes could not be learned. These are the families of the CLIP video features.

**Training** (`training/trainer.py`): random 2 min clips, validation on whole videos.
Loss = BCE(solo) on unmasked windows + 0.5 × CE(instrument) on solo windows, with class
weights ∝ 1/√frequency (65 guitars vs 4 flutes). AdamW, stop after 20 epochs without validation progress.
The best epoch is chosen on the validation loss. Tried (option `train.select_on`, removed since, in `f315eaf`): choosing it on the AP of
p(solo) improves window AP (0.790 → 0.816) but hurts the F1 of solos with instrument (0.585 → 0.535).

**Decoding** (`inference/postprocess.py`): smoothing of p(solo), **hysteresis** threshold, short gaps filled, short
zones removed. Hysteresis: a zone extends as long as p(solo) ≥ `low` and is kept only if it reaches `threshold`
at least once. A single threshold often kept only the middle of a solo (edges at p ≈ 0.4): the `panns_ctx` run
had 33 such fragments (IoU < 0.5), vs 13 for the base.
Then each zone is **split where the instrument changes**: 33 of the 111 pairs of consecutive solos follow each other
without a pause (sax then guitar), so a single "solo" zone contains several of them. An instrument part shorter than
`min_part_s` is merged with its neighbor. This threshold is separate from `min_solo_s`: before, a 15 s sax solo in the
middle of a zone was absorbed when `min_solo_s` = 22 s, even when the instrument head saw the change.
The 7 parameters (high and low thresholds, smoothings, minimum durations) are chosen by grid search on validation,
maximizing the F1 with the right instrument. `low` and `min_part_s` default to `null` (= old behavior), so old
`decode_params.json` files stay valid. **Result (CV re-decoding)**: the grid keeps neither hysteresis nor
`min_part_s` for the base model (F1 with instrument 0.585, unchanged). For `panns_ctx`, it only keeps
`min_part_s` = 15 s and stronger smoothing (0.537 → 0.542). Decoding is therefore not the bottleneck.

**Semi-HMM decoding** (`inference/semi_hmm.py`): used by default by `predict.py` and `evaluate.py` when the run has a
`semihmm_params.json` (`--decoder regles` to go back to the rules above). Instead of applying rules one after
another, it looks for the best segmentation of the **whole** song into "no solo" / "guitar solo" / "sax
solo"..., combining p(solo), p(instrument), the usual duration of a solo and the transitions observed in the
annotations. 4 settings instead of 7, no retraining. `train.py` tunes it at the end when there are several folds;
for an existing run:

```powershell
.venv\Scripts\python.exe scripts/eval_semihmm.py --run outputs/runs/bigru_mert_panns_video
```

**Result (CV, base model)**, for two trainings of the same model (A = `bigru_mert_panns_video`, B = the same
retrained with another seed):

| | A, rules | A, semi-HMM | B, rules | B, semi-HMM |
|---|---|---|---|---|
| F1 with instrument, settings chosen on 4 folds and evaluated on the 5th | 0.547 | 0.601 | 0.463 | 0.491 |
| F1 with instrument, settings chosen and evaluated on the same videos (`cv_report.json` protocol, optimistic) | 0.585 | 0.628 | 0.522 | 0.567 |
| Chained solos (≤ 3 s) merged, out of 35 | 13 | 7 | 12 | 14 |

The semi-HMM has a better F1 than the rules on both trainings (+0.05 and +0.03), but it only separates chained
solos better on A. And **0.601 is not a reliable reference**: between A and B, the F1 changes by 0.08 (rules) to
0.11 (semi-HMM), more than the semi-HMM gain. A difference of a few hundredths between two models trained only
once is therefore inconclusive, including for the other comparisons in this README.

`cv_report.json` keeps the rule scores; the semi-HMM ones are in `semihmm_report.json`.

**Final model = ensemble of the 5 folds** (`inference/predictor.py`): mean of the probabilities of the 5 models, decoding
with the parameters chosen on all the out-of-fold predictions. No retraining on all of dev: the
number of epochs would have to be guessed without validation, and the mean of 5 models is more stable.

**Metrics** (`evaluation/`):

| Level | Measure |
|---|---|
| Windows | AUC, AP, F1 of p(solo) (windows within ±1 s of a boundary ignored) |
| Solos | a predicted solo and an annotated solo match if IoU ≥ 0.5: precision, recall, F1, **F1 with the right instrument** (the main figure), median error on start and end |
| Instrument alone | on **annotated** solos: learned head vs **zero-shot baseline**, accuracy and balanced accuracy |

**Zero-shot baseline** (`baselines/zero_shot.py`, no training): AudioSet probabilities from PANNs + CLIP from the
video, grouped by family. PANNs hears the whole band (the piano accompanying a sax stays loud): each family
is therefore compared with its usual level in the song, and the family that "rises" during the segment is chosen.

**Logistic regression baseline** (`baselines/logistic.py`, `scripts/train_baseline.py`, CPU, a few seconds
per fold): same features, same folds, same decoding and same output files as the BiGRU, but **without a temporal
model**. One logistic regression for p(solo), another (multinomial, balanced classes) for the instrument;
MERT = mean of the 13 layers. Two variants:
- `logreg_mert_panns_video`: each 0.5 s window is classified alone;
- `logreg_ctx16_mert_panns_video` (`--context-s 16`): the mean of the features over ± 8 s is added.

The comparison with the BiGRU (`cv_report.json`) tells what reading time brings. If the `ctx16` variant
catches up with the BiGRU, it is the context that matters, not the recurrent architecture.

**Audio normalization per song** (not kept, code removed: option `--song-norm`, last in `bcb9e4e`): MERT and PANNs are standardized on each video (mean and standard deviation over the whole
video, per dimension). Only what changes relative to the rest of the song remains, and recording differences
between concerts (1974 vs 2019) disappear. No re-extraction, and applicable to a new video.
**Result (CV)**: worse than the base, F1 with instrument 0.534 vs 0.585. False positives go from 34
to 55 and fragments from 26 to 46. The model learns faster and overfits earlier (best epochs 2 to 4
vs 5 to 13). Recent recordings (2010-2029) improve (35 → 43 solos out of 66), but old ones
(1970-1989) regress (22 → 18 out of 43). Bringing each dimension to unit variance in an old, low-contrast
recording amplifies its small variations (noise, audience), which the model takes for solos.

**Intros taken for solos** (script `intro_report.py`, removed since, in commit `f6f0563`). Reference run
`bigru_mert_panns_video`, semi-HMM fold by fold, corrected annotations (76 videos, 180 solos): 111 found,
43 false positives, 69 missed, F1 with instrument 0.635. "Start" = the first 15 seconds of the video.
- **10 of the 43 false positives are intros**: no annotated solo there, 8 out of 10 last 18 to 35 s
  (Sade *Smooth Operator*, Muddy Waters, Marcus Miller *Panther*...). Out of 58 videos that do not start with a
  solo, the model takes an intro for a solo in 10. To listen to again: a few may be unannotated solos.
- 7 other false positives start at the beginning but touch a real solo (intro stuck to the solo, merged solos).
- The **18 solos annotated at the start** are well detected: 14 found, 3 badly split, only 1 missed (T-Bone Walker).

Likely cause: the BiGRU learns on randomly drawn 2 min clips, whose memory starts from zero as at the
real start of a video; and a uniformly drawn clip rarely covers the first seconds. It therefore cannot
learn that the start of a song is often an intro.

Tried, **not kept**: a semi-HMM that knows the start of the video (probability of starting with a solo, 24 %, and
a duration specific to these solos, ~100 s vs 52 s). Result: 43 → 42 false positives, the 10 intros remain. The network
gives p(solo) ≈ 0.87 on these intros: ~30 score points for "solo" vs ~2 for the start of the video. Decoding
cannot correct a network that sure of itself without a forced rule (removing solos shorter than ~40 s at the start: 43 → 37).

**Model track, tested (inconclusive, see the summary at the top; code removed, last in `bcb9e4e`)**:
- **`pos`** modality (`--modalities ...,pos`): 4 values per window, distance to the start and to the
  end of the video over 30 s and 120 s, computed on the whole video (also correct within a clip);
- **clips that start at the beginning** (`train.start_crop_p`, `--start-crop-p`): 25 % of training clips
  start at 0:00, so that the model sees intros. 0 = same draws as before.

**Comparison done: 3 seeds, same seeds on both sides** (base vs `pos` + 25 % of clips at the start). To redo it,
from commit `bcb9e4e` (`git switch --detach bcb9e4e`):

```powershell
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --seed 1
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video,pos --start-crop-p 0.25 --seed 1
.venv\Scripts\python.exe scripts/compare_runs.py base="outputs/runs/bigru_mert_panns_video_seed*" pos="outputs/runs/bigru_mert_panns_video_pos_start25_seed*"
```
Result: `outputs/logs/intro_compare.log`. `train.py` uses `cuda` by default, otherwise `mps` (Apple
Silicon Mac GPU), otherwise the CPU.

Judged on the number of **intros taken** (10 for the reference) and **start solos found** (14 out of 18), then
on the mean F1: 0.589 ± 0.004, intros taken 8.7 vs 8 on average, within the noise.

### Test set (`scripts/evaluate.py`, run once)

**Selection rule, fixed before looking at the test** (16.12.2026): data = dev + YouTube videos; decoder = the one
with the best mean over the 3 YouTube seeds in validation (semi-HMM 0.613 vs rules 0.606); run = the seed with the
best validation F1 (seed 3, 0.643). The final model is the ensemble of the 5 fold models of
`bigru_mert_panns_video_yt_seed3`, evaluated **once** on the 20 test videos (35 solos), never used before.

```powershell
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --seed 3 --name bigru_mert_panns_video_yt_seed3
.venv\Scripts\python.exe scripts/evaluate.py --run outputs/runs/bigru_mert_panns_video_yt_seed3 --decoder semi_hmm
```

| Test (20 videos, 35 solos) | Final model |
|---|---|
| Windows: AUC / AP | 0.935 / **0.901** |
| Solos: **F1 with instrument** | **0.656** (validation, seed 3: 0.643) |
| Solos: precision / recall | 0.724 / 0.600 |
| Solos found / predicted | 21 / 35 found, 29 predicted |
| With the intro/solo rule | 0.677 (2 predictions at the start not counted as false alarms) |
| Median boundary error (start, end) | 5.0 s, 4.0 s |
| Instrument on annotated solos: learned / zero-shot CLIP (balanced) | 0.943 (0.952) / 0.771 (0.744) |

- **The model generalises to unseen concerts**: test F1 0.656 is in line with validation (0.643 for this seed,
  0.613 ± 0.027 over 3 seeds), and window AP is 0.901 vs 0.862 in validation.
- **35 solos is a small test set**: one more solo found moves the F1 by about 0.03.
- **Possible leak, small**: 2 of the 35 test solos come from a concert that also has a song in dev (Dexter Gordon
  and Hampton Hawes Trio, 1973; see [Data](#data), split). Same musicians and venue, different solos.

**Additional evaluation, not used for any choice.** After the final test, the test set was also run once on the
earlier reference model without the YouTube videos (`bigru_mert_panns_video`): F1 with instrument 0.590 (precision
0.692, recall 0.514, 18 / 35 found), window AP 0.880. The final model had already been chosen and evaluated; this
second score is reported for transparency, not to compare the two models (the 0.066 gap is about two solos on 35).

### Two scores: strict and with the intro/solo rule

**Finding.** We listened again to the false alarms at the start of the videos: they are **intros that can be mistaken for
a solo** (a single instrument in the foreground before the theme), or **unannotated solos**. These are
annotation ambiguities more than model errors, and neither the model (`pos`, clips at the start) nor the decoding
(semi-HMM that knows the start) manage to tell them apart.

**Intro/solo rule** (`INTRO_START_S = 15` in `evaluation/metrics.py`). A predicted solo is an **"intro/solo"** if:
1. it **starts within the first 15 seconds** of the video;
2. it is **matched to no** annotated solo (IoU < 0.5 with all of them);
3. it **overlaps no** annotated solo.

In the **"with intros"** score, an intro/solo is **not a false alarm** (it is removed from the predicted
solos). Nothing else changes.

**Limits, chosen so that the score stays honest:**
- **The strict score remains the main score.** It does not change, and **it is the one used to tune the decoding**
  (`tune_params`, semi-HMM choice fold by fold). The "with intros" score is a **second reading of the same
  predictions**, never an objective: otherwise the decoding would learn that predicting a solo at the start is free.
- **It is a change in the counting rule, not an improvement of the model.** Both scores are always
  given together, with the **number of predictions not counted**.
- **One-way**: a real solo at the start that is **missed** still counts as missed. Only extra predictions are
  excused.
- **A prediction that touches an annotated solo remains an error** (badly split solo, intro merged with the solo).
- **15 s was not tuned on the errors**: it is the "start" already used to count intros before this choice.
  **No duration limit** (it would be one more arbitrary threshold): a prediction that starts at 7 s and lasts 2 min
  is excused; this is visible in the number of predictions not counted.
- **It also hides the real false alarms at the start.** On dev, we listened to them; on test, we will not be able
  to check this without looking at the predictions. Since the rule is automatic, it applies to test without manual
  choices.
- **Forgotten solos found by listening** must be **added to the CSV as real solos** (annotation
  fix, also useful for learning): the rule is for ambiguous intros, not for fixing annotations.

**Where it shows up:** `train.py` / `evaluate.py` (line "With the intro/solo rule"), `eval_semihmm.py`
("+ intro/solo rule", writes `f1_inst_intro`, `f1_intro`, `precision_intro`, `n_intro` to
`semihmm_report.json`), `compare_runs.py` ("semi-HMM + intro/solo" column, mean ± std).
**No need to retrain**: rerunning
`scripts/eval_semihmm.py --run <run>` (a few minutes) adds both scores to an existing run.

**In the output** (`predict.py`, JSON and CSV): each predicted solo has a **`type`** column: `intro_solo` if it starts
within the first 15 seconds (cannot be decided: intro or solo), otherwise `solo`. **It is kept** with its
timecodes and instrument, so it can still be added to the archives; the printed table flags it.

**Result on the current best model** (`bigru_mert_panns_video`, mert + panns + video, corrected annotations,
76 videos, 180 solos; same predictions and same settings for both scores):

| Fold by fold (honest figure) | Strict F1 inst | F1 inst + intro/solo | Diff | Precision strict → intro/solo | Not counted |
|---|---|---|---|---|---|
| **semi-HMM** | **0.635** | **0.654** | +0.019 | 0.721 → 0.771 | 10 / 154 predicted |
| rules | 0.599 | 0.617 | +0.018 | 0.652 → 0.695 | 10 / 164 predicted |

Recall does not change (0.617 with the semi-HMM: 111 solos found out of 180). The 10 intro/solos not counted are
those listed in `outputs/logs/intro_report.log` (Sade, Van Morrison ×2, Lonnie Liston Smith ×2, Muddy Waters, Marcus Miller,
Jacob Collier, Gary Moore, Dédé Ceccarelli), one of which lasts 78 s (Lonnie Liston Smith, 15 → 93 s).
A single training: for the mean over 3 seeds, rerun `eval_semihmm.py` on the `..._seed{1,2,3}` runs
then `compare_runs.py`.

### Error diagnosis (`scripts/diagnose_errors.py`)

Gives **one cause to each annotated solo** and a type to each false alarm, for one run (semi-HMM, settings chosen
fold by fold; run `eval_semihmm.py` first). Writes `<run>/diagnostic.json`, read by `compare_runs.py`.

```powershell
.venv\Scripts\python.exe scripts/diagnose_errors.py --run outputs/runs/bigru_mert_panns_video
```

Current best model (`bigru_mert_panns_video`, 180 solos, F1 inst 0.635):

| Cause | Solos |
|---|---|
| found, right instrument | 106 (59 %) |
| wrong instrument | 5 |
| **merged** with a neighboring solo (one prediction covers >= 50 % of both) | **29** |
| **badly split** (touched, IoU < 0.5) | **14** |
| missed, but the network hears it (p(solo) >= 0.5 on >= 50 % of the windows): removed by decoding | 2 (+1 halfway) |
| missed, the network does not hear it | 23 (Dr Feelgood ×4, Elton John ×3, Mira, Polo Hofer, Mahavishnu, Don Burrows ×2...) |

False alarms (43): 24 **touch an annotated solo** (overflow, merge), 10 at the start of the video (intro/solo
rule), 9 isolated (p(solo) 0.52 to 0.83: maybe unannotated solos, to listen to).

- **Boundaries are the main problem**: 43 missed solos (merged or badly split) and 24 false alarms.
- **Short solos** (< 30 s): 15 found out of 51 (14 merged, 13 not heard, 5 badly split, 2 removed by
  decoding). Beyond 2 min: 93 % found.
- **Decoding is not to blame**: without any per-solo penalty (`solo_cost = 0`), +3 short solos found but
  +18 false alarms; the best fixed `solo_cost` only gains ~0.01, on the same data (optimistic).
- **Merged solos where the instrument changes**: 15 out of 29. The network only sees the change in 2 transitions
  out of 7 (short bass taken for the sax in Sade, synth taken for a guitar in Deep Purple, clarinet for
  brass...): cutting at a predicted instrument change would recover almost nothing.

### Boundary accuracy (`scripts/boundary_report.py`)

The segment F1 (IoU >= 0.5) mixes "solo missed" and "solo found but badly cut". Following the Jazz Structure Dataset
(Balke et al., TISMIR 2022), starts and ends are also scored **on their own**: a predicted start (end) is right if it
falls within ± tolerance of an annotated start (end), with one-to-one matching, closest first
(`evaluation/boundaries.py`). Rereads the out-of-fold predictions and `semihmm_report.json` (run `eval_semihmm.py`
first); writes `<run>/boundary_report.json`.

```powershell
.venv\Scripts\python.exe scripts/boundary_report.py --run outputs/runs/bigru_mert_panns_video
```

Best model (`bigru_mert_panns_video`, semi-HMM fold by fold, 76 videos, 180 solos, F1 inst 0.635):

| Precision / recall / F1 | ± 0.5 s | ± 3 s | ± 5 s |
|---|---|---|---|
| starts | 0.16 / 0.13 / 0.14 | 0.47 / 0.40 / 0.43 | 0.53 / 0.45 / 0.49 |
| ends | 0.10 / 0.08 / 0.09 | 0.43 / 0.37 / 0.40 | 0.51 / 0.44 / 0.47 |

| Each annotated boundary vs the closest prediction (right = ± 3 s) | right | early | late | nothing within ± 30 s |
|---|---|---|---|---|
| starts (180) | 72 (40 %) | 27 (15 %) | 25 (14 %) | 56 |
| ends (180) | 66 (37 %) | 27 (15 %) | 28 (16 %) | 59 |
| starts of found solos only (111) | 65 (59 %) | 26 (23 %) | 20 (18 %) | 0 |
| ends of found solos only (111) | 61 (55 %) | 28 (25 %) | 22 (20 %) | 0 |

- **No systematic delay**: early and late are balanced and the signed median is 0 s (absolute median 2 s for starts,
  3 s for ends). The director's 1-3 s delay is compensated by the bidirectional model.
- **Missing boundaries dominate**: about a third of the annotated boundaries have no prediction within 30 s (missed
  or merged solos), which matches the error diagnosis above.
- ± 0.5 s is the size of a window and the annotations are approximate (the loss ignores ± 1 s around them): this
  column says little. The 13 solos annotated at 0:00 have a "free" start (62 % right); they are counted apart in the
  JSON.

### "Boundaries" track: negative, code removed

Keep in the loss the center of short gaps between two solos and weight ×3 the non-solo windows within 10 s
of a solo (`--gap-weight`). Seed 1: semi-HMM F1 inst 0.581 → 0.578, merged solos 36 → 41 (the goal was to reduce
them). The code was removed from main; it is in commit `06853b2`.

**Note**: validation figures are a bit optimistic (the threshold and early stopping are chosen on
validation). The honest figure is the test one, to be computed only once, when all choices are made.

### TCN track: temporal convolutions instead of the BiGRU

On par with the BiGRU, kept as an option.

**Result (3 seeds, `outputs/logs/tcn_comparison.txt`)**: semi-HMM 0.590 ± 0.025 vs 0.607 ± 0.017 for the
BiGRU, rules 0.572 ± 0.029 vs 0.546 ± 0.016, AP 0.832 vs 0.833. The differences are within the noise and the TCN
is not more stable. The BiGRU remains the default model.

**Why**: reading time matters (logistic regression without a temporal model tops out at 0.487 F1 with
instrument, vs 0.585 for the BiGRU, old annotations). The current problem is mostly **instability**: the
same BiGRU retrained varies by 0.08 to 0.11 in F1. A TCN (*temporal convolutional network*) is the common model in
sound event detection. Without recurrence, it usually trains more stably, and the reach of its
context is fixed in advance instead of being learned.

**Model** (`models/temporal.py`, `model.temporal: tcn` or `--temporal tcn`): the rest of the model does not change
(projections, Modality Dropout, 2 heads), only the BiGRU is replaced.

| Component | Choice | Why |
|---|---|---|
| Blocks | 6 residual blocks: LayerNorm → 1D convolution (kernel 3) → GELU → dropout, + input | each block adds context without damaging what the previous ones see |
| Dilations | 1, 2, 4, 8, 16, 32 (`tcn_dilations`) | each window sees 127 windows, i.e. **±31.5 s**: a solo lasts ~1 min |
| Centered convolutions | not causal | like the BiGRU, sees before and after (1-3 s director delay) |
| Width | 96 channels (`tcn_channels`) | ~186,000 parameters for the temporal part, like the BiGRU (~174,000): the comparison does not measure a size effect |
| Padding | reset to zero before each block | a padded clip in a batch gives the same result as alone (tested) |

Old checkpoints (without a `temporal` key) reload as a BiGRU. The run name starts with `tcn_` instead of
`bigru_`. `--seed` and `scripts/compare_runs.py` come from the song-centred audio track (commit `4491b66`).

**Comparison done**: 3 seeds per model, same modalities. Measured duration on CPU: ~26 s per epoch for the
TCN, ~50 s for the BiGRU. To redo it (the launcher was removed):

```powershell
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --temporal tcn --seed 1
.venv\Scripts\python.exe scripts/compare_runs.py bigru="outputs/runs/bigru_mert_panns_video_seed*" tcn="outputs/runs/tcn_mert_panns_video_seed*"
```

Ideas if we come back to it: a longer context (dilation 64: ±63.5 s).

### Experiments removed from the code: Foote novelty, XGBoost judge, Demucs stems

Two attempts to better **segment** solos from the BiGRU output, without retraining it (out-of-fold
predictions of the `bigru_mert_panns_video` run). Both negative: the code was removed from main (it remains in the git
history, commits `bfa61cd` and `3625025`).

**Foote novelty** (idea from the Jazz Structure Dataset, Balke et al., TISMIR 2022). On the cached features (MERT
averaged over layers + PANNs, normalized per video), the 8 s before and the 8 s after are compared at each instant
(checkerboard kernel on the self-similarity matrix): the curve peaks where the sound changes clearly, for example
when one soloist hands over to another. Used as a **bonus on the "solo → chained solo" transition** of the semi-HMM,
to cut two adjacent solos. Source (audio, video, both), kernel width and weight chosen on 4 folds and
evaluated on the 5th. Result over 4 runs: F1 inst difference with the semi-HMM alone in [−0.006 ; +0.011],
[−0.026 ; +0.005], [−0.020 ; 0] and [−0.056 ; +0.002] (95 % CI): no gain.

**XGBoost judge.** Instead of a single decoding, many candidate solos are proposed (rules with several settings,
semi-HMM, cuts at instrument changes and at Foote novelty peaks: ~970 candidates per video, 91 %
of annotated solos reachable). For each candidate, about twenty features: BiGRU probabilities inside and
around, slopes at the edges, instrument stability, MERT / PANNs / video contrasts with the surroundings, novelty
at the boundaries. XGBoost predicts the candidate's IoU with the closest true solo, then the set of
non-overlapping candidates with the maximum score is kept (dynamic programming). Trained and thresholded on 4 folds, evaluated on the 5th.

| | F1 inst | Precision | Recall | Short solos found |
|---|---|---|---|---|
| semi-HMM (reference) | **0.633** | 0.703 | 0.617 | 31 % |
| XGBoost, BiGRU output only | 0.601 | 0.660 | 0.572 | 24 % |
| XGBoost + pre-BiGRU features | 0.552 | 0.662 | 0.511 | 16 % |

Adding the pre-BiGRU features makes it **worse** (95 % CI of the difference with the semi-HMM: [−0.154 ; −0.008]):
with ~76 videos, the judge overfits. The BiGRU has already summarized most of these features.

**Demucs stem levels** (inconclusive). Idea: MERT and PANNs say *which* instruments play, not which one is in
*front*; an accompanying guitar and a soloing guitar sound alike, but its level against the other tracks changes.
Demucs `htdemucs_6s` (frozen) splits the stereo audio at 44.1 kHz into 6 stems (drums, bass, other, vocals, guitar,
piano); only energies are kept, per 0.5 s window, over the full band and 4 frequency bands. From these, a `stems`
modality of 25 values: share of each stem in the mix, its deviation from its usual share in the song (raw and
smoothed over 16 s), each stem against all the others (16 s), and the mix volume against the song median. No train
statistics, so nothing leaks between folds. Result (5-fold CV, semi-HMM, F1 with instrument): **0.555** with stems,
vs **0.491** and **0.601** for two trainings of the same model without them: the spread between trainings is larger
than the effect. The stems branch was never pushed and has been deleted: the code is not kept.

### Tracks never merged: video_rel, song-centred audio, musician identity

These three tracks lived on their own branches and were never merged into main; the branches were then deleted. Their
code is kept by the tags `archive/video-rel`, `archive/song-centred` and `archive/musician-identity` (the commits given
below).

**`video_rel` modality: negative** (commit `685ce85`). *Finding* (`scripts/diagnose_video.py`, raw video features of
the 76 dev videos, no training): at Montreux, the director shows the soloist. During a solo, the most likely
instrument family of the main person (CLIP) is the soloist's in 83 % of solos; the soloist's family is more visible
during the solo than outside in 88 % (mean p 0.46 vs 0.23), and clearly more (+0.1) than in the 30 s just before in
71 %. This holds for 14 of the 18 solos the model does not hear at all. Shot changes, on the other hand, say nothing
about boundaries (≈ 11 cuts per minute; a cut within ± 2 s of a solo start: 52 %, by chance 58 %).
*Hypothesis*: the model gets the on-screen instrument as an **absolute** value, which says nothing when the
guitarist is the leader and always on screen; the useful signal is **relative**.
*Change*: a `video_rel` modality (12 values per window): for each of the 6 families seen on screen, the deviation from
the video mean and the rise over the previous 30 s (instrument smoothed over ± 2 s), computed from the 24 cached
video features.

| Mean over 3 seeds (same seeds, same Mac) | base | video_rel | gap |
|---|---|---|---|
| F1 inst, semi-HMM fold by fold | 0.602 ± 0.019 | 0.599 ± 0.035 | −0.003 |
| F1 inst, rules | 0.574 ± 0.014 | 0.537 ± 0.035 | −0.036 |
| Window AP | 0.862 | 0.859 | −0.003 |
| Solos found (right instrument) | 104.7 | 100.7 | −4.0 |
| Solos not heard (the goal) | 15.3 | 17.7 | +2.3 |
| False alarms | 58.3 | 52.0 | −6.3 |

Why it does not help, although the camera does show the soloist: the model needs the reverse implication ("an
instrumentalist put forward ⇒ solo"), which is often false (riff, break, theme played together); `video_rel` alone
predicts solo windows with an AP of 0.51 for 0.40 by chance (linear probe on MERT + PANNs: 0.74). The BiGRU already
gets the on-screen instrument and reads 2 min both ways, so it can compute the rise itself. The targeted cases
(≈ 15 solos not heard out of 180, all different styles) are too few to learn when to trust the image over the audio:
even finding them all would gain ≈ 0.04 F1, against a 0.02-0.035 spread between seeds.

**Song-centred audio and modality removed at inference** (commit `4a0d398`).
- *`mert_c`, `panns_c` (not tested with the BiGRU)*: MERT and PANNs with the video mean removed, **added** next to the
  raw audio (unlike `--song-norm`, which replaced it and divided by the standard deviation). The model would see the
  sound as it is AND what changes relative to the rest of the song. An out-of-fold linear probe improves on all 4
  periods, 1970s included: window AP 0.711 → 0.733 (MERT) and 0.654 → 0.700 (PANNs). Cost: ~180,000 more parameters.
  Never trained with the BiGRU on several seeds.
- *Modality zeroed at inference (done)*, `scripts/eval_drop_modality.py`: should audio and video be two separate
  models, in case the audio "drowns" the video in the joint model? Test without retraining: the 5 models of
  `bigru_mert_panns_video` recompute their validation predictions with one modality set to zero (what Modality
  Dropout already does in training), then the semi-HMM cuts the solos (76 videos, corrected annotations; 40 % of
  windows are solos, so chance AP = 0.40):

| The model sees | Window AP | F1 inst | Solos found / predicted (180) | Right instrument (annotated solos) |
|---|---|---|---|---|
| everything | 0.868 | **0.635** | 111 / 154 | 88 % |
| everything but the video | 0.861 | **0.585** | 105 / 162 | 87 % |
| the video only | 0.659 | 0.311 | 60 / 154 | 77 % |

  The joint model already uses the video: without it, F1 drops by 0.05, in all 5 folds (rules: 0.599 → 0.523). The
  video mostly removes false solos (precision 0.72 → 0.65), which barely shows on the window AP (−0.007). The video
  alone has a real signal (AP 0.66, instrument right 77 %, probably thanks to CLIP). Two separate models were
  therefore dropped: the most a separate video model could add is capped by the video's total contribution (~0.05),
  the same order as the gap between two seeds. Limits: one training only; not an ablation (a model trained without
  video might compensate better).

**Musician identity (`pid`) and boundary head: negative** (commit `77a5eec`). *Target*: two consecutive solos **of
the same instrument** (guitar then guitar, gap <= 20 s; 15 pairs in dev), which audio cannot separate and cutting at
an instrument change cannot either. Idea: recognize **who** is on screen across shot changes (ByteTrack only follows
a person within a shot).
- A CLIP pilot (generic embedding of the main person) separated shots, lighting and set, not people: dropped.
- `pid` modality: for the main person, every 0.5 s, a **face** vector (InsightFace `buffalo_l`, ArcFace, 512 values,
  when a face is visible: 68 % of images, median per video) and a **body** vector (DINOv2 `facebook/dinov2-base`, 768
  values). Faces are clustered into identities over the whole video (similarity >= 0.4); an image without a face goes
  to the identity whose body is closest (>= 0.5). The model gets 7 summary values per window (known identity, its
  share of the screen, `pid_switch`: is the identity that dominated the 10 s before still there in the 10 s after?,
  face and body novelty, continuous presence before / after).
- An optional **boundary head**: a third output, p(boundary between two solos), used by decoding to cut a zone.
- *Diagnostic*: the majority identity changes in 39/43 (91 %) chains of different instruments, but also in the middle
  of 36/106 (34 %) solos (same musician, the camera switches target) and in 8/15 same-instrument pairs: identity is
  well recognized, but it follows the editing as much as the soloist.

| Run (CV, 79 videos, same Mac) | F1 solos | F1 inst | Window AP | Start / end error | Same-instrument pairs separated |
|---|---|---|---|---|---|
| `mert,panns,video` (Mac reference) | **0.597** | **0.574** | 0.773 | 3.5 / 5.0 s | 0/15 (11 merged) |
| + `pid` | 0.579 | 0.545 | **0.784** | **3.0 / 3.5 s** | 0/15 (8 merged) |
| + boundary head | 0.564 | 0.547 | 0.759 | 3.5 / 4.0 s | 0/15 (10 merged) |
| + `pid` + boundary head | 0.573 | 0.527 | 0.768 | 3.0 / 6.0 s | 0/15 (10 merged) |

`pid` slightly helps the AP, the boundaries and the instrument, but not the solo F1 (gaps within run-to-run noise).
With the boundary head, the decoding grid **never** chooses to cut: at the pair junctions p(boundary) is no higher than
in the middle of solos (~12 training pairs per fold is too few). Cutting on `pid_switch` at decoding, without
retraining, does not work either: forced at 0.9, 5/15 pairs are separated but 102/171 true solos are cut in two
(F1 0.23). Same-instrument chained solos remain a known limit: more annotated examples, or an audio transition
signal, would be needed.

## Future work

Video feature ideas we did not have time to test.

### Without re-extraction

New features computable from `features/pose/` (`extract_video_features.py --features-only`, ~2 min,
no video and no GPU):

| Idea | In one sentence | Status |
|---|---|---|
| `main_is_singer` | CLIP "singer" probability of the main person: a close-up on the singer rather signals *no* solo | to measure |
| Crowd shot | many people, all small, none dominant: tells the model when to distrust `has_inst` (the audience has no instrument) | to measure |
| Cut density (10 s) | the editing rhythm rather than an isolated cut (alone, a cut says nothing: AUC 0.50) | to measure |
| Main motion ÷ others | does the filmed musician move more than those accompanying them? | to measure |

### With partial re-extraction

**Make more use of CLIP.** The only CLIP-based video feature is the best one; those computed by hand
from the skeletons are weak. The useful signal seems to be in **what the image shows**, more than in
motion. Today, CLIP only sees the main person and only 15 probabilities are kept.

| Addition | Benefit |
|---|---|
| CLIP embedding of the whole image (512 values, ~2/s) | visual equivalent of MERT: the model learns by itself what signals a solo (framing, lighting, stage) |
| Zero-shot shot type ("close-up of a musician playing", "wide shot of the band", "the audience"...) | directly measures the director's choice, and spots shots of the audience |
| CLIP on the 3 largest people | how many musicians with an instrument are visible |

Cost: **partial re-extraction** (the frames are not kept), but **without YOLO**: the boxes of all
the people are already in `features/pose/`. A CLIP-only pass at 2 frames/s, estimated at 20-40 min on GPU.

## Authors

Kevan Lam and Théo Schlaeppi (EPFL, CS-433). The commit history uses several Git identities for the same two people:

| Git identity in the history | Author |
|---|---|
| `TheoSchlaeppi`, `Théo Schlaeppi` | Théo Schlaeppi |
| `Kenneth Lam`, `julie` | Kevan Lam |
