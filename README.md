# Spotify Track Decision Support System

A machine-learning system that helps an editorial team handle **thousands of newly uploaded tracks per day**:

1. **Playlist routing** – assigns each track to one of 8 playlist categories from its audio features.
2. **Hit-potential score** – flags tracks that deserve priority editorial review.
3. **Country spread** – predicts whether a track will chart in one country, 2-5 countries or 6+ countries, using real Spotify Top 200 charts from 68 countries.

Course project for BİL4011 – Machine Learning (final assignment).

**Live demo:** https://spotify-track-decision-support-4tfxenvrprcrvupg9ez8dh.streamlit.app/

## Why two models?

Genre is strongly tied to how a track sounds, so routing is a good fit for audio features. "Will it be a hit?" depends heavily on the artist's existing audience, so it is treated as a secondary, assistive score rather than the headline prediction. The ablation below quantifies this.

## Data

| Dataset | Used for | Source |
|---|---|---|
| Spotify Tracks Dataset (114k rows, `track_genre`) | Playlist labels | Kaggle / Hugging Face: `maharshipandya/spotify-tracks-dataset` |
| "Almost a million Spotify tracks" (~0.9M rows) | Hit model (popularity, artist followers, release year) | Zenodo record 11453410 |
| Spotify Charts (20.3M Top 200 rows, 2017-2021, 69 regions) | Spread labels (number of countries a song charted in) | Kaggle: `dhruvildave/spotify-charts` |
| Spotify 1.2M+ Songs and Spotify Dataset 1921-2020 (600k+) | Audio features for charted songs | Kaggle: `rodolfofigueroa/spotify-12m-songs`, `yamaerenay/spotify-dataset-19212020-600k-tracks` |

Raw data is **not** included in this repo (large files). Please check each dataset page for its license terms before reuse.

### Data preparation (`Kodlar/01_prepare_data.py`)

- 114 genres were mapped by hand to **8 playlist categories** (Pop, Rock, Metal, Dance/Electronic, Hip-Hop/R&B, Latin/World, Acoustic/Folk, Chill/Instrumental). Content-type genres (children, comedy, disney, kids, show-tunes) were excluded.
- Tracks that fall into more than one category (9,401) and duplicate title+artist pairs were removed → **69,600 tracks, 16,010 artists**.
- Hit label: track popularity in the **top 25% of its release year**; tracks with popularity 0 and invalid release years were removed → **665,223 tracks**.

### Spread data (`Kodlar/05_prepare_spread.py`)

No dataset gives this label directly, so it is built here by joining the charts with the audio-feature datasets.

- Only Top 200 charts are used; the "Global" chart is excluded because it is not a country.
- A song is its normalised title + first artist, so single/album versions with different Spotify ids count once: 118,834 ids → **103,015 songs**.
- Label: number of distinct countries the song charted in → **One country (1) / 2-5 countries / 6+ countries**.
- Audio features are matched by Spotify id first (34,418), then by title + artist (4,822) → **39,240 songs (38%)**.
- **Artist history without leakage:** for each song, the number of countries and songs the artist had charted with *before* the song's first chart day.
- **More pre-release information**, all computed only from charts *before* the song's first chart day: how many countries the artist's earlier songs reached on average, the artist's main market (the country with most of their earlier songs, or 'Global' if they had already charted in 6+ countries), the number of artists on the track and the release month.
- The model uses songs that first charted in **2018-2020 (24,825 songs, 7,554 artists)**: in 2017 an artist's earlier history is not visible yet, and in 2021 only 20% of songs could be matched to audio features.

## Methodology

- **No artist leakage:** train/test splits and cross-validation are grouped by artist (`GroupShuffleSplit`, `GroupKFold`). The hit data has no artist id, so the pair (followers, artist popularity) is used as a proxy.
- Models: Logistic Regression (baseline), Random Forest, HistGradientBoosting; hyperparameters tuned with `RandomizedSearchCV` (macro-F1 for playlists, PR-AUC for hits).
- Class imbalance handled with `class_weight="balanced"`; metrics reported are macro-averaged.
- Extra check for the hit model: **temporal split** (train ≤ 2021, test ≥ 2022).
- Spread model: same artist-grouped split and `GroupKFold` cross-validation, `RandomizedSearchCV` for Random Forest and HistGradientBoosting, an ablation over feature groups and a temporal split (train 2018-2019, test 2020).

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

### Spread model – does the sound or the artist decide how far a song travels?

Test set: 4,569 songs by artists never seen in training. Classes: one country 66%, 2-5 countries 21%, 6+ countries 14%. Accuracy alone is misleading here because always predicting "one country" already scores 70%, so **macro F1 is the main metric**.

| Feature set (same tuned Random Forest, same test set) | Macro F1 |
|---|---|
| Majority-class baseline | 0.275 |
| Audio only | 0.452 |
| Artist history only (countries and songs charted before) | 0.602 |
| Audio + artist history | 0.611 |
| **+ new pre-release information (deployed)** | **0.637** |
| + countries on the first chart day (early warning, after release) | 0.743 |

The result agrees with the hit model on a completely different label (real charts instead of Spotify's popularity score): **the artist's track record explains most of the spread; audio adds a little.**

**New pre-release information**, each added on its own to audio + artist history: how far the artist's earlier songs spread on average +0.023, the artist's main market +0.008, release month +0.007, number of artists on the track +0.000. The deployed feature set was chosen by 5-fold cross-validation on the training artists (0.639 without the new information, 0.658 with it), not by the test set. Temporal test (train 2018-2019, test 2020): macro F1 0.446 audio only, 0.642 audio + artist history, 0.666 with all pre-release information.

| Model (all pre-release features) | 5-fold CV macro F1 |
|---|---|
| Logistic Regression | 0.638 ± 0.011 |
| HistGradientBoosting | 0.655 ± 0.014 |
| **Random Forest (deployed, tuned: 0.660)** | **0.658 ± 0.011** |

**Calibration – can the percentages be trusted?** Class-weighted models give inflated scores, so the deployed model is calibrated (sigmoid, chosen before testing) on a separate group of training artists. The prediction is the outcome whose calibrated chance is highest *relative to how common it is*, which keeps rare outcomes visible like `class_weight="balanced"` does.

| Test set | Log loss | Brier score | Macro F1 |
|---|---|---|---|
| Before calibration | 0.626 | 0.356 | 0.634 |
| **After calibration (deployed)** | **0.575** | **0.321** | 0.626 |

Log loss and Brier score, which check the chances of all three outcomes, improve clearly; the top-outcome calibration error (ECE) was already low and stays about the same (0.034 → 0.039). Calibration fixes the per-class chances (see `results/spread_calibration.png`) at the cost of 0.008 macro F1, because the calibrated model is fitted on 80% of the training artists. Using confidence like an editorial queue: deciding automatically only when one outcome has at least 70% chance covers 69% of songs with 87% accuracy; at 80% it covers 50% of songs with 93% accuracy (`results/spread_confidence_coverage.png`).

Deployed Random Forest (calibrated) on the test set: accuracy 0.727, macro F1 0.626, balanced accuracy 0.660, macro specificity 0.845.

In the app, **Start from a real song** lets the user search 39,240 charted songs (2017-2021); the sliders are filled with that song's real audio features and its artist is selected on the *Country Spread* tab, so nobody has to guess values like 'energy 0.6'.

Limitations: only songs that reached at least one Top 200 chart are included, so the model answers "how far will it spread if it charts?", not "will it chart?". Widely spread songs were matched to audio features more often (66%) than one-country songs (33%). Six regions joined the charts late (e.g. Russia, Ukraine, South Korea). The label boundaries (1 / 2-5 / 6+) are a design choice.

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
python Kodlar/05_prepare_spread.py        # joins charts + audio features -> spread_data.parquet
python Kodlar/06_train_spread.py          # spread model + ablation + temporal test
```

Data paths default to `C:\Makine_Ogrenmesi`; override with `--data-dir`.

## Repository layout

```
Kodlar/        app.py and training scripts
models/        deployed models (playlist, hit, spread) and the artist history table
results/       metrics (JSON/CSV) and figures (confusion matrices, ablations, artist effect)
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
