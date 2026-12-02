# Spotify Track Decision Support System

A machine-learning system that helps an editorial team handle **thousands of newly uploaded tracks per day**:

1. **Playlist routing** – assigns each track to one of 8 playlist categories from its audio features.
2. **Hit-potential score** – flags tracks that deserve priority editorial review.

Course project for BİL4011 – Machine Learning (final assignment).

**Live demo:** https://spotify-track-decision-support-4tfxenvrprcrvupg9ez8dh.streamlit.app/

## Why two models?

Genre is strongly tied to how a track sounds, so routing is a good fit for audio features. "Will it be a hit?" depends heavily on the artist's existing audience, so it is treated as a secondary, assistive score rather than the headline prediction. The ablation below quantifies this.

## Data

| Dataset | Used for | Source |
|---|---|---|
| Spotify Tracks Dataset (114k rows, `track_genre`) | Playlist labels | Kaggle / Hugging Face: `maharshipandya/spotify-tracks-dataset` |
| "Almost a million Spotify tracks" (~0.9M rows) | Hit model (popularity, artist followers, release year) | Zenodo record 11453410 |

Raw data is **not** included in this repo (large files). Please check each dataset page for its license terms before reuse.

### Data preparation (`Kodlar/01_prepare_data.py`)

- 114 genres were mapped by hand to **8 playlist categories** (Pop, Rock, Metal, Dance/Electronic, Hip-Hop/R&B, Latin/World, Acoustic/Folk, Chill/Instrumental). Content-type genres (children, comedy, disney, kids, show-tunes) were excluded.
- Tracks that fall into more than one category (9,401) and duplicate title+artist pairs were removed → **69,600 tracks, 16,010 artists**.
- Hit label: track popularity in the **top 25% of its release year**; tracks with popularity 0 and invalid release years were removed → **665,223 tracks**.

## Methodology

- **No artist leakage:** train/test splits and cross-validation are grouped by artist (`GroupShuffleSplit`, `GroupKFold`). The hit data has no artist id, so the pair (followers, artist popularity) is used as a proxy.
- Models: Logistic Regression (baseline), Random Forest, HistGradientBoosting; hyperparameters tuned with `RandomizedSearchCV` (macro-F1 for playlists, PR-AUC for hits).
- Class imbalance handled with `class_weight="balanced"`; metrics reported are macro-averaged.
- Extra check for the hit model: **temporal split** (train ≤ 2021, test ≥ 2022).

## Results

### Playlist model (held-out test set, 14,214 tracks, unseen artists)

| Model | Accuracy | Macro F1 | Notes |
|---|---|---|---|
| Majority-class baseline | 0.222 | – | |
| Random Forest (tuned) | 0.488 | 0.446 | very large file (hundreds of MB), not deployable |
| **HistGradientBoosting (deployed)** | **0.472** | **0.441** | 7 MB; macro specificity 0.924 |
| Random Forest (compact) | 0.467 | 0.433 | 56 MB |

Per-class recall (deployed model): Metal 0.80 · Chill/Instrumental 0.65 · Acoustic/Folk 0.58 · Dance/Electronic 0.57 · Latin/World 0.33 · Rock 0.31 · Hip-Hop/R&B 0.29 · Pop 0.28. The weak classes are broad or overlapping labels (see the error analysis in the project report).

### Hit model – what information actually helps? (PR-AUC, random = 0.259)

| Feature set | PR-AUC | ROC-AUC |
|---|---|---|
| Audio only | 0.427 | 0.708 |
| + year, explicit, album size | 0.469 | 0.727 |
| + artist followers | 0.590 | 0.808 |
| + artist popularity, #artist genres | 0.628 | 0.846 |

Audio alone carries limited signal; artist recognition drives most of the lift. `artist_popularity` may partly be derived from track popularity, so the last row should be read with caution. Temporal test: PR-AUC 0.424 (audio only) vs 0.680 (full set); this test set differs from the one above, so the two numbers are not directly comparable.

## Run locally

```bash
pip install -r requirements.txt
streamlit run Kodlar/app.py
```

The app looks for models in `models/` (next to or one level above `app.py`).

### Reproduce training

```bash
pip install pandas numpy scikit-learn joblib pyarrow matplotlib
python Kodlar/01_prepare_data.py          # builds parquet files from the raw CSVs
python Kodlar/02_train_playlist.py        # playlist model + metrics + plots
python Kodlar/04_train_hit.py             # hit model + ablation + temporal test
```

Data paths default to `C:\Makine_Ogrenmesi`; override with `--data-dir`.

## Repository layout

```
Kodlar/        app.py and training scripts
models/        deployed models (HistGradientBoosting playlist model, hit model)
results/       metrics (JSON/CSV) and figures (confusion matrix, ablation)
requirements.txt
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (check that `models/` contains the two `.joblib` files and the raw data is **not** committed).
2. On share.streamlit.io choose "New app", select the repo, and set the main file path to `Kodlar/app.py`.
3. Under "Advanced settings" select the same Python version you trained with (3.12) and make sure `requirements.txt` pins the same scikit-learn version as your local environment.

## Limitations

- Labels come from a hand-made mapping of Spotify genres; ambiguous tracks (≈10% of unique tracks) were dropped.
- Audio features only: no lyrics, language, or listening behaviour. Categories defined by language/region (Latin/World) are hard to separate by sound.
- "Hit" is a relative, release-year-normalised definition based on Spotify's popularity score, not sales or chart data.
- Spotify's audio-feature endpoints were reported as closed to new apps (verify the current status), so new tracks must come with features in the dataset format or from another extractor.
