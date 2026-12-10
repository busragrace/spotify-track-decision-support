"""
app.py - Spotify Track Decision Support System (Streamlit)

Run: streamlit run app.py
Models: models/playlist_model_HistGradientBoosting.joblib, models/hit_model.joblib
and (optional) models/spread_model.joblib + models/spread_artist_history.csv
(Loaded from 'models' directory next to app.py or its parent directory;
can be overridden via the MODEL_DIR environment variable.)
"""
import json
import os
import re
import unicodedata
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Track Decision Support System", page_icon="🎧", layout="wide")

HERE = Path(__file__).resolve().parent
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
         "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature"]
PLAYLIST_FILE = "playlist_model_HistGradientBoosting.joblib"
HIT_FILE = "hit_model.joblib"
SPREAD_FILE = "spread_model.joblib"
ARTIST_FILE = "spread_artist_history.csv"
LIBRARY_FILE = "song_library.csv.gz"
REVIEW_THRESHOLD = 0.45


def find_dir(sub):
    env = os.environ.get("MODEL_DIR")
    cands = ([Path(env)] if env and sub == "models" else []) + [HERE / sub, HERE.parent / sub]
    for c in cands:
        if c.exists():
            return c
    return HERE / sub


MODEL_DIR = find_dir("models")
RESULT_DIR = find_dir("results")


def mtime(name, folder=None):
    """File change time: passed to the cached loaders so a retrained model is picked up."""
    path = (folder or MODEL_DIR) / name
    return path.stat().st_mtime if path.exists() else None


@st.cache_resource
def load_bundle(name, changed=None):
    path = MODEL_DIR / name
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_artists(changed=None):
    path = MODEL_DIR / ARTIST_FILE
    if not path.exists():
        return None
    df = pd.read_csv(path, keep_default_na=False)
    # Most widely charted artists first, so famous names are easy to find
    return df.sort_values(["prior_countries", "prior_songs"], ascending=False).reset_index(drop=True)


@st.cache_data
def load_library(changed=None):
    """Charted songs (2017-2021) with audio features, for 'start from a real song'."""
    path = MODEL_DIR / LIBRARY_FILE
    if not path.exists():
        return None
    lib = pd.read_csv(path, keep_default_na=False)
    lib["label"] = lib["title"] + " — " + lib["first_artist"] + " (" + lib["year"].astype(str) + ")"
    return lib.drop_duplicates("label").reset_index(drop=True)


@st.cache_data
def load_json(name, changed=None):
    path = RESULT_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


playlist = load_bundle(PLAYLIST_FILE, mtime(PLAYLIST_FILE))
hit = load_bundle(HIT_FILE, mtime(HIT_FILE))
spread = load_bundle(SPREAD_FILE, mtime(SPREAD_FILE))
artists = load_artists(mtime(ARTIST_FILE)) if spread is not None else None
library = load_library(mtime(LIBRARY_FILE))

# ---------------------------------------------------------------- slider state
# Every audio widget has a key, so choosing a real song can fill them all at once.
DEFAULTS = {"danceability": 0.6, "energy": 0.6, "valence": 0.5, "acousticness": 0.2,
            "instrumentalness": 0.0, "speechiness": 0.07, "liveness": 0.15, "loudness": -7.0,
            "tempo": 120.0, "key": 5, "mode": 1, "time_signature": 4, "explicit": False, "duration_s": 210}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(f"f_{_k}", _v)
st.session_state.setdefault("spread_n_artists", 1)
st.session_state.setdefault("spread_month", 6)


def apply_song():
    """Copy the chosen song's audio features into the sliders (values clipped to slider ranges)."""
    label = st.session_state.get("song_pick")
    if library is None or not label:
        return
    r = library.loc[library["label"] == label].iloc[0]
    for c in ["danceability", "energy", "valence", "acousticness", "instrumentalness",
              "speechiness", "liveness"]:
        st.session_state[f"f_{c}"] = round(float(np.clip(r[c], 0, 1)), 2)
    st.session_state["f_loudness"] = round(float(np.clip(r["loudness"], -40, 0)) * 2) / 2
    st.session_state["f_tempo"] = float(round(np.clip(r["tempo"], 40, 220)))
    st.session_state["f_key"] = int(r["key"]) if 0 <= int(r["key"]) <= 11 else 5
    st.session_state["f_mode"] = int(r["mode"])
    st.session_state["f_time_signature"] = int(r["time_signature"]) if int(r["time_signature"]) in (1, 3, 4, 5) else 4
    st.session_state["f_explicit"] = bool(int(r["explicit"]))
    st.session_state["f_duration_s"] = int(np.clip(round(r["duration_ms"] / 5000) * 5, 30, 600))
    if "n_artists" in r:
        st.session_state["spread_n_artists"] = int(np.clip(r["n_artists"], 1, 10))
        st.session_state["spread_month"] = int(r["release_month"])
    # Also pick the song's artist on the Country Spread tab, if the artist is in the history table
    if artists is not None:
        match = artists.loc[artists["artist_key"] == r["artist_key"], "artist"]
        if len(match):
            st.session_state["spread_mode"] = "Known artist"
            st.session_state["spread_artist"] = match.iat[0]

if playlist is None:
    st.error(f"Playlist model not found: {MODEL_DIR / PLAYLIST_FILE}\n\n"
             "Please run 02_train_playlist.py first.")
    st.stop()


# ---------------------------------------------------------------- prediction functions
def to_explicit(col):
    """explicit may arrive as 0/1, True/False or text in a CSV; missing -> 0."""
    if not isinstance(col, pd.Series):
        return int(bool(col))
    return (col.astype(str).str.strip().str.lower()
            .isin(["1", "1.0", "true", "yes", "t"]).astype(int))


def norm_artist(s):
    """Same normalisation as 05_prepare_spread.py, used to look up an artist."""
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    return re.sub(r"\s+", " ", s).strip()


def predict_playlist(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in AUDIO:
        X[c] = df[c]
    X["explicit"] = to_explicit(df.get("explicit", 0))
    X["log_duration"] = np.log1p(pd.to_numeric(df.get("duration_ms", 210_000)).fillna(210_000))
    X = X[playlist["features"]]
    proba = playlist["model"].predict_proba(X)
    classes = list(playlist["classes"])
    out = pd.DataFrame(proba, columns=classes, index=df.index)
    return out


def predict_hit(df: pd.DataFrame):
    """Hit probability for rows that have artist metadata (followers, popularity, release year).

    Rows with missing metadata get NaN instead of disabling the score for the whole file.
    """
    if hit is None:
        return None
    need = ["artist_followers", "artist_popularity", "release_year"]
    if not all(c in df.columns for c in need):
        return None
    ok = df[need].notna().all(axis=1)
    if not ok.any():
        return None
    full = df
    df = df[ok]
    X = pd.DataFrame(index=df.index)
    for c in AUDIO:
        X[c] = df[c]
    X["release_year"] = df["release_year"]
    X["explicit"] = to_explicit(df.get("explicit", 0))
    X["album_total_tracks"] = df.get("album_total_tracks", 10)
    X["log_followers"] = np.log1p(df["artist_followers"])
    X["artist_popularity"] = df["artist_popularity"]
    X["n_artist_genres"] = df.get("n_artist_genres", 2)
    X = X[hit["features"]].fillna({"album_total_tracks": 10, "n_artist_genres": 2})
    out = pd.Series(np.nan, index=full.index, name="hit_probability")
    out.loc[df.index] = hit["model"].predict_proba(X)[:, 1]
    return out


ARTIST_COLS = ["prior_countries", "prior_songs", "prior_mean_spread", "prior_home"]
NEW_ARTIST = {"prior_countries": 0, "prior_songs": 0, "prior_mean_spread": 0.0, "prior_home": ""}


def predict_spread(df: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """Calibrated chances for 'Tek ulke' (1), 'Birkac ulke' (2-5), 'Yaygin' (6+ countries).

    `info` has one row per track: prior_countries, prior_songs, prior_mean_spread, prior_home,
    n_artists, release_month. Same feature recipe as add_features() in 06_train_spread.py.
    """
    info = info.set_axis(df.index)
    X = pd.DataFrame(index=df.index)
    for c in AUDIO:
        X[c] = df[c]
    X["explicit"] = to_explicit(df.get("explicit", 0))
    X["log_duration"] = np.log1p(pd.to_numeric(df.get("duration_ms", 210_000)).fillna(210_000))
    X["log_prior_countries"] = np.log1p(info["prior_countries"].astype(float))
    X["log_prior_songs"] = np.log1p(info["prior_songs"].astype(float))
    X["log_prior_mean_spread"] = np.log1p(info["prior_mean_spread"].astype(float))
    X["n_artists"] = info["n_artists"].astype(int)
    X["release_month"] = info["release_month"].astype(int)
    levels = spread.get("home_levels", ["", "Global"])
    home = info["prior_home"].fillna("").where(info["prior_home"].fillna("").isin(levels), "Other")
    for h in levels + ["Other"]:
        X["home_" + (h or "none").replace(" ", "_")] = (home == h).astype(int)
    X = X[spread["features"]]
    return pd.DataFrame(spread["model"].predict_proba(X), columns=spread["classes"], index=df.index)


def spread_decision(probs: pd.DataFrame) -> pd.Series:
    """Same rule as training: calibrated chance divided by how common the outcome is."""
    priors = spread.get("priors")
    if not priors:
        return probs.idxmax(axis=1)
    return (probs / pd.Series(priors)[probs.columns]).idxmax(axis=1)


SPREAD_NAMES = {"Tek ulke": "One country", "Birkac ulke": "2-5 countries", "Yaygin": "6+ countries"}


# ---------------------------------------------------------------- header
st.title("🎧 Track Decision Support System")
st.caption("Routes uploaded tracks to the most suitable playlist category and generates a "
           "'high-potential' score for editorial review.")

tab1, tab_spread, tab2, tab3 = st.tabs(["Single Track", "Country Spread", "Batch Upload (CSV)",
                                        "About the Models"])

# ------------------------------------------------------------- SINGLE TRACK
with tab1:
    if library is not None:
        st.selectbox(
            "🔎 Start from a real song (optional)", library["label"].tolist(), index=None,
            key="song_pick", on_change=apply_song,
            placeholder=f"Search {len(library):,} songs that charted on Spotify in 2017-2021…",
            help="Fills the audio sliders with the song's real Spotify audio features. "
                 "Then change any slider to ask 'what if this song were more acoustic?'.")
        if st.session_state.get("song_pick"):
            picked = library.loc[library["label"] == st.session_state["song_pick"]].iloc[0]
            st.caption(f"Sliders filled from **{picked['title']}** by **{picked['first_artist']}**. "
                       f"In reality it charted in **{picked['n_countries']}** "
                       f"countr{'y' if picked['n_countries'] == 1 else 'ies'} (this song is part of the "
                       "spread model's training data, so it is not a fair test).")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Audio Features")
        v = {}
        v["danceability"] = st.slider("Danceability", 0.0, 1.0, step=0.01, key="f_danceability")
        v["energy"] = st.slider("Energy", 0.0, 1.0, step=0.01, key="f_energy")
        v["valence"] = st.slider("Valence (Positiveness)", 0.0, 1.0, step=0.01, key="f_valence")
        v["acousticness"] = st.slider("Acousticness", 0.0, 1.0, step=0.01, key="f_acousticness")
        v["instrumentalness"] = st.slider("Instrumentalness", 0.0, 1.0, step=0.01, key="f_instrumentalness")
        v["speechiness"] = st.slider("Speechiness", 0.0, 1.0, step=0.01, key="f_speechiness")
        v["liveness"] = st.slider("Liveness", 0.0, 1.0, step=0.01, key="f_liveness")
        v["loudness"] = st.slider("Loudness (dB)", -40.0, 0.0, step=0.5, key="f_loudness")
        v["tempo"] = st.slider("Tempo (BPM)", 40.0, 220.0, step=1.0, key="f_tempo")
        v["key"] = st.selectbox("Key (0=C ... 11=B)", list(range(12)), key="f_key")
        v["mode"] = st.selectbox("Mode (0=Minor, 1=Major)", [0, 1], key="f_mode")
        v["time_signature"] = st.selectbox("Time Signature (beats/bar)", [3, 4, 5, 1], key="f_time_signature")
        v["explicit"] = int(st.checkbox("Explicit Content", key="f_explicit"))
        v["duration_ms"] = int(st.slider("Duration (seconds)", 30, 600, step=5, key="f_duration_s")) * 1000
    with c2:
        st.subheader("Artist Metadata (for Hit Score, optional)")
        use_artist = st.checkbox("Include artist metadata", value=True,
                                 disabled=hit is None,
                                 help="The hit model requires artist followers and popularity.")
        if hit is None:
            st.info("Hit model not found (04_train_hit.py may not have been executed).")
        followers = st.number_input("Artist Followers", 0, 200_000_000, 50_000, step=1000)
        a_pop = st.slider("Artist Popularity (0-100)", 0, 100, 40)
        year = st.slider("Release Year", 1950, 2026, 2024)
        album_n = st.slider("Total Tracks in Album", 1, 40, 10)
        n_gen = st.slider("Artist Genre Count", 0, 10, 2)

    row = pd.DataFrame([v])
    if use_artist and hit is not None:
        row = row.assign(artist_followers=followers, artist_popularity=a_pop,
                         release_year=year, album_total_tracks=album_n, n_artist_genres=n_gen)

    proba = predict_playlist(row).iloc[0].sort_values(ascending=False)
    st.divider()
    r1, r2 = st.columns([3, 2])
    with r1:
        st.subheader("Playlist Recommendation")
        st.metric("Top Predicted Category", proba.index[0], f"{proba.iloc[0]*100:.0f}% probability")
        st.markdown("**Top 3 playlists:** " + " · ".join(
            f"{i + 1}. {name} ({p * 100:.0f}%)" for i, (name, p) in enumerate(proba.head(3).items())))
        st.bar_chart(proba.rename("Probability"), horizontal=True)
        if proba.iloc[0] < REVIEW_THRESHOLD:
            st.caption("⚠️ Low model confidence (top category below 45%). "
                       "Editorial review is recommended.")
    with r2:
        st.subheader("Hit Potential")
        hp = predict_hit(row)
        if hp is None:
            st.write("Not calculated because artist metadata was omitted.")
        else:
            p = float(hp.iloc[0])
            st.metric("Hit Probability", f"{p*100:.0f}%")
            if p >= hit["threshold"]:
                st.success("High Potential: Prioritize for editorial review.")
            else:
                st.info("Standard Flow.")
            st.caption("Note: 'Hit' is defined as the top 25% of tracks within the same release year.")

# ------------------------------------------------------------- COUNTRY SPREAD
with tab_spread:
    st.subheader("How far will this track spread?")
    st.write("Predicts whether the track will chart in **one country**, **2-5 countries** or "
             "**6+ countries** (Spotify daily Top 200, 68 countries, 2017-2021). "
             "It uses the audio features set on the *Single Track* tab plus the artist's chart history.")
    if spread is None:
        st.info("Spread model not found. Run 05_prepare_spread.py and 06_train_spread.py first.")
    else:
        a1, a2 = st.columns([2, 3])
        with a1:
            mode = st.radio("Artist", ["Known artist", "New artist", "Enter history manually"],
                            horizontal=False, key="spread_mode")
            if mode == "Known artist" and artists is not None and len(artists):
                name = st.selectbox("Search artist (charted 2017-2021)", artists["artist"].tolist(),
                                    key="spread_artist", help="History = countries and songs the artist charted "
                                                              "with up to the end of 2021.")
                rec = artists.loc[artists["artist"] == name].iloc[0]
                art = {c: rec[c] for c in ARTIST_COLS}
            elif mode == "Enter history manually":
                n_c = st.slider("Countries the artist has charted in before", 0, 68, 3)
                art = {"prior_countries": n_c,
                       "prior_songs": st.number_input("Songs the artist has charted with before", 0, 500, 5),
                       "prior_mean_spread": st.slider("Average countries per earlier song", 0.0, 68.0, 1.5, 0.5)}
                if n_c == 0:
                    art["prior_home"] = ""
                elif n_c >= 6:
                    art["prior_home"] = "Global"  # same rule as 05_prepare_spread.py
                else:
                    markets = [h for h in spread.get("home_levels", []) if h not in ("", "Global")]
                    art["prior_home"] = st.selectbox(
                        "Artist's main market", ["Other"] + markets,
                        help="Country with most of the artist's earlier chart songs. Artists who charted in "
                             "6+ countries count as 'Global' automatically.")
            else:
                art = dict(NEW_ARTIST)
            n_art = st.number_input("Artists on the track (1 = solo, 2+ = feat./duet)", 1, 10,
                                    key="spread_n_artists")
            month = st.selectbox("Release month", list(range(1, 13)), key="spread_month",
                                 format_func=lambda m: pd.Timestamp(2020, m, 1).strftime("%B"))
            home_txt = art["prior_home"] or "none yet"
            st.caption(f"Artist history used: **{int(art['prior_countries'])} countries**, "
                       f"**{int(art['prior_songs'])} songs**, on average **{float(art['prior_mean_spread']):.1f} "
                       f"countries per song**, main market: **{home_txt}**.")

        info = pd.DataFrame([{**art, "n_artists": n_art, "release_month": month}])
        sp = predict_spread(pd.DataFrame([v]), info).iloc[0]
        decision = spread_decision(sp.to_frame().T).iat[0]
        with a2:
            st.metric("Predicted spread", SPREAD_NAMES[decision], f"{sp[decision] * 100:.0f}% chance")
            st.bar_chart(sp.rename(index=SPREAD_NAMES).rename("Chance"), horizontal=True)
            if sp.max() < 0.5:
                st.caption("⚠️ Low confidence (no outcome above 50%). Editorial review is recommended.")
            st.caption("Chances are calibrated: when the model says 70%, about 7 in 10 such songs "
                       "really spread that far on the test set. The prediction gives rare outcomes "
                       "(2-5 and 6+ countries) extra weight, so it can differ from the highest bar.")

        st.markdown("#### Same song, different artist")
        st.caption("The audio stays the same; only the artist changes, using typical profiles of real artists. "
                   "This shows the project's main finding: spread depends more on the artist than on the sound.")
        profiles = pd.DataFrame(spread.get("profiles", [
            {"profile": "New artist", **NEW_ARTIST}]))
        prof_info = profiles[ARTIST_COLS].assign(n_artists=n_art, release_month=month)
        what_if = predict_spread(pd.DataFrame([v] * len(profiles)), prof_info)
        order = [str(x).replace("Yeni sanatci", "New artist").replace("ulke", "countries")
                 for x in profiles["profile"]]
        order = [o.replace("1 countries", "1 country") for o in order]
        long = (what_if.rename(columns=SPREAD_NAMES).assign(profile=order)
                .melt(id_vars="profile", var_name="Spread", value_name="Chance"))
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("profile:O", sort=order, title="Artist has charted in … before"),
                y=alt.Y("Chance:Q", scale=alt.Scale(domain=[0, 1]), title="Chance (calibrated)"),
                color=alt.Color("Spread:N", sort=list(SPREAD_NAMES.values()))),
            width="stretch")
        st.caption("Artists who became famous after 2021 appear as new artists.")

# ------------------------------------------------------------- BATCH UPLOAD
with tab2:
    st.write("Simulate daily track ingestion: upload a CSV file to classify each track and rank "
             "by hit potential score.")
    st.markdown("**Required columns:** " + ", ".join(AUDIO) +
                "  \n**Optional columns:** explicit, duration_ms, track_name, "
                "artist_followers, artist_popularity, release_year, album_total_tracks, n_artist_genres, "
                "artist_name, n_artists, release_month (for country spread)")
    up = st.file_uploader("Upload CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in AUDIO if c not in df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            df = df.dropna(subset=AUDIO).reset_index(drop=True)
            probs = predict_playlist(df)
            res = pd.DataFrame({"track_name": df.get("track_name", pd.Series(range(len(df)))),
                                "predicted_category": probs.idxmax(axis=1),
                                "confidence": probs.max(axis=1).round(3)})
            hp = predict_hit(df)
            if hp is not None:
                res["hit_probability"] = hp.round(3)
                res["high_potential"] = hp >= hit["threshold"]
                res = res.sort_values("hit_probability", ascending=False)
            if spread is not None and "artist_name" in df.columns and artists is not None:
                hist = artists.assign(k=artists["artist_key"].map(norm_artist)).drop_duplicates("k").set_index("k")
                keys = df["artist_name"].fillna("").map(norm_artist)
                info = pd.DataFrame({c: keys.map(hist[c]) for c in ARTIST_COLS})
                info = info.fillna(NEW_ARTIST)
                info["n_artists"] = pd.to_numeric(df.get("n_artists", 1), errors="coerce")
                info["release_month"] = pd.to_numeric(df.get("release_month", 6), errors="coerce")
                info = info.fillna({"n_artists": 1, "release_month": 6})
                sp = predict_spread(df, info)
                res["predicted_spread"] = spread_decision(sp).map(SPREAD_NAMES)
                res["chance_6plus_countries"] = sp["Yaygin"].round(3)
                res["artist_known"] = keys.isin(hist.index)
            res["needs_editorial_review"] = res["confidence"] < REVIEW_THRESHOLD
            st.dataframe(res, width="stretch")
            st.download_button("Download predictions (CSV)", res.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------------------------------------- ABOUT THE MODELS
def show_image(name, caption):
    path = RESULT_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


with tab3:
    st.write("All scores are measured on a held-out test set of **artists the model never saw "
             "during training**, so they reflect performance on new artists.")
    pm = load_json("playlist_metrics_HistGradientBoosting.json", mtime("playlist_metrics_HistGradientBoosting.json", RESULT_DIR))
    hm = load_json("hit_metrics.json", mtime("hit_metrics.json", RESULT_DIR))
    sm = load_json("spread_metrics.json", mtime("spread_metrics.json", RESULT_DIR))

    rows = []
    if pm:
        rows.append({"Model": "Playlist routing (8 classes)", "Algorithm": pm["model"],
                     "Accuracy": pm["test_accuracy"], "Macro F1": pm["test_f1_macro"],
                     "Macro specificity": pm["test_specificity_macro"],
                     "Baseline": f"majority class acc. {pm['majority_class_baseline_acc']}"})
    if hm:
        full = [r for r in hm["ablation"] if r["ozellik_seti"] == "4_ses_meta_sanatci_tam"
                and r["model"] == "HistGradientBoosting"]
        if full:
            f = full[0]
            rows.append({"Model": "Hit potential (top 25% of year)", "Algorithm": "HistGradientBoosting",
                         "Accuracy": f["accuracy"], "Macro F1": f["f1"], "Macro specificity": f["specificity"],
                         "Baseline": f"random PR-AUC {hm['hit_rate_test']:.3f} (model {f['pr_auc']})"})
    if sm:
        rows.append({"Model": "Country spread (3 classes)", "Algorithm": sm["model"],
                     "Accuracy": sm["test"]["accuracy"], "Macro F1": sm["test"]["f1_macro"],
                     "Macro specificity": sm["test"]["specificity_macro"],
                     "Baseline": f"majority class F1 {sm['baseline_majority']['f1_macro']}"})
    if rows:
        st.subheader("Test results")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("For the hit model, F1 / specificity are for the 'hit' class at the threshold chosen "
                   "on validation data.")

    st.subheader("1. Playlist routing")
    st.write("Audio features only. 114 Spotify genres were mapped to 8 playlist categories. "
             f"If the top category is below {REVIEW_THRESHOLD:.0%}, the track is sent to an editor.")
    c1, c2 = st.columns(2)
    with c1:
        show_image("playlist_confusion_matrix_HistGradientBoosting.png", "Confusion matrix (row-normalised)")
    with c2:
        show_image("playlist_feature_importance_HistGradientBoosting.png", "Permutation feature importance")

    st.subheader("2. Hit potential")
    st.write("Which information helps? Audio alone carries limited signal; artist recognition drives most "
             "of the lift. `artist_popularity` may be partly derived from track popularity (possible leakage).")
    show_image("hit_ablation.png", "Hit model ablation (PR-AUC)")

    st.subheader("3. Country spread")
    if sm:
        cov = sm.get("coverage", {})
        st.write(f"Built by joining Spotify daily Top 200 charts (2017-2021) with two audio-feature datasets. "
                 f"{cov.get('matched', 0):,} of {cov.get('songs', 0):,} charted songs were matched; "
                 f"the model uses {sm['n_train'] + sm['n_test']:,} songs that first charted in 2018-2020. "
                 "Artist history only counts charts *before* the song's first chart day (no leakage).")
        t = sm["temporal"]
        full_t = t.get("4_yayin_oncesi_tam", t["3_ses_gecmis"])
        st.write(f"Temporal test (train 2018-2019, test 2020): macro F1 "
                 f"{t['1_sadece_ses']['f1_macro']} with audio only, "
                 f"{t['3_ses_gecmis']['f1_macro']} with audio + artist history, "
                 f"{full_t['f1_macro']} with all pre-release information.")
        if sm.get("feature_gain"):
            names = {"(yok: ses + gecmis)": "Audio + artist history (starting point)",
                     "sanatci_sayisi": "+ number of artists on the track",
                     "cikis_ayi": "+ release month",
                     "onceki_ortalama_yayilma": "+ how far the artist's earlier songs spread",
                     "ev_ulkesi": "+ artist's main market"}
            gain = pd.DataFrame(sm["feature_gain"]).assign(eklenen=lambda g: g["eklenen"].map(names).fillna(g["eklenen"]))
            st.markdown("**What does each new piece of information add?** (macro F1 on the test set, one at a time)")
            st.dataframe(gain.rename(columns={"eklenen": "Information", "f1_macro": "Macro F1", "fark": "Change"}),
                         hide_index=True, width="stretch")
            if sm.get("feature_set_cv"):
                cvs = sm["feature_set_cv"]
                st.caption("The deployed feature set was chosen by cross-validation on the training artists "
                           f"(without new information: {cvs['3_ses_gecmis']['f1_macro']}, with it: "
                           f"{cvs['4_yayin_oncesi_tam']['f1_macro']}), not by looking at the test set.")
    c1, c2 = st.columns(2)
    with c1:
        show_image("spread_ablation.png", "Which information explains spread? (macro F1)")
        show_image("spread_confusion_matrix.png", "Confusion matrix (test)")
    with c2:
        show_image("spread_artist_effect.png", "Same audio, different artist history")
        show_image("spread_feature_importance.png", "Permutation feature importance")

    if sm and sm.get("calibration"):
        st.subheader("Can we trust the percentages?")
        cal = sm["calibration"]
        st.write("Class-weighted models give inflated scores. The spread model is **calibrated** on a separate "
                 "group of training artists (sigmoid method, chosen before testing), so its percentages can be "
                 "read as real chances. For log loss, Brier score and ECE lower is better. Log loss and Brier "
                 "(which check all three outcomes) improve clearly; ECE only checks the top outcome, was already "
                 "low and stays about the same.")
        tbl = pd.DataFrame({
            "Model": ["Before calibration", "After calibration (deployed)"],
            "Log loss": [cal["uncalibrated"]["log_loss"], cal["calibrated_sigmoid"]["log_loss"]],
            "Brier score": [cal["uncalibrated"]["brier"], cal["calibrated_sigmoid"]["brier"]],
            "Calibration error (ECE)": [cal["uncalibrated"]["ece_top"], cal["calibrated_sigmoid"]["ece_top"]],
            "Macro F1": [cal["uncalibrated"]["f1_macro"], cal["calibrated_sigmoid"]["f1_macro"]],
        })
        st.dataframe(tbl, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            show_image("spread_calibration.png", "Reliability: closer to the diagonal = more honest percentages")
        with c2:
            show_image("spread_confidence_coverage.png", "Only deciding when confident: accuracy vs share of songs")
        if sm.get("confidence_coverage"):
            cc = pd.DataFrame(sm["confidence_coverage"])
            row = cc[cc["esik"] == 0.7]
            if len(row):
                r0 = row.iloc[0]
                st.caption(f"Example: if the system decides automatically only when one outcome has at least 70% "
                           f"chance, it decides for {r0['kapsam']:.0%} of songs with {r0['dogruluk']:.0%} accuracy, "
                           "and sends the rest to an editor.")

    st.subheader("Limitations")
    st.markdown(
        "- Playlist labels come from a hand-made genre mapping; ambiguous tracks were dropped.\n"
        "- Audio features only: no lyrics, language or listening behaviour.\n"
        "- 'Hit' is relative to Spotify's popularity score, not sales.\n"
        "- Country spread: only songs that reached at least one Top 200 chart are included, and "
        "widely spread songs were matched to audio features more often (66% vs 33%).\n"
        "- Spotify's audio-feature API is closed to new apps, so new tracks need features in this format.")
