"""
app.py - Spotify Track Decision Support System (Streamlit)

Run: streamlit run app.py
Models: models/playlist_model_HistGradientBoosting.joblib and models/hit_model.joblib
(Loaded from 'models' directory next to app.py or its parent directory;
can be overridden via the MODEL_DIR environment variable.)
"""
import json
import os
from pathlib import Path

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


def find_dir(sub):
    env = os.environ.get("MODEL_DIR")
    cands = ([Path(env)] if env and sub == "models" else []) + [HERE / sub, HERE.parent / sub]
    for c in cands:
        if c.exists():
            return c
    return HERE / sub


MODEL_DIR = find_dir("models")
RESULT_DIR = find_dir("results")


@st.cache_resource
def load_bundle(name):
    path = MODEL_DIR / name
    if not path.exists():
        return None
    return joblib.load(path)


playlist = load_bundle(PLAYLIST_FILE)
hit = load_bundle(HIT_FILE)

if playlist is None:
    st.error(f"Playlist model not found: {MODEL_DIR / PLAYLIST_FILE}\n\n"
             "Please run 02_train_playlist.py first.")
    st.stop()


# ---------------------------------------------------------------- prediction functions
def predict_playlist(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for c in AUDIO:
        X[c] = df[c]
    X["explicit"] = df.get("explicit", 0)
    X["explicit"] = X["explicit"].astype(int)
    X["log_duration"] = np.log1p(df.get("duration_ms", 210_000))
    X = X[playlist["features"]]
    proba = playlist["model"].predict_proba(X)
    classes = list(playlist["classes"])
    out = pd.DataFrame(proba, columns=classes, index=df.index)
    return out


def predict_hit(df: pd.DataFrame):
    """Returns hit probability if artist metadata (followers, popularity, release year) is present."""
    if hit is None:
        return None
    need = ["artist_followers", "artist_popularity", "release_year"]
    if not all(c in df.columns for c in need) or df[need].isna().any().any():
        return None
    X = pd.DataFrame(index=df.index)
    for c in AUDIO:
        X[c] = df[c]
    X["release_year"] = df["release_year"]
    X["explicit"] = df.get("explicit", 0)
    X["explicit"] = X["explicit"].astype(int)
    X["album_total_tracks"] = df.get("album_total_tracks", 10)
    X["log_followers"] = np.log1p(df["artist_followers"])
    X["artist_popularity"] = df["artist_popularity"]
    X["n_artist_genres"] = df.get("n_artist_genres", 2)
    X = X[hit["features"]]
    return pd.Series(hit["model"].predict_proba(X)[:, 1], index=df.index, name="hit_probability")


# ---------------------------------------------------------------- header
st.title("🎧 Track Decision Support System")
st.caption("Routes uploaded tracks to the most suitable playlist category and generates a "
           "'high-potential' score for editorial review.")

tab1, tab2, tab3 = st.tabs(["Single Track", "Batch Upload (CSV)", "About the Models"])

# ------------------------------------------------------------- SINGLE TRACK
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Audio Features")
        v = {}
        v["danceability"] = st.slider("Danceability", 0.0, 1.0, 0.6, 0.01)
        v["energy"] = st.slider("Energy", 0.0, 1.0, 0.6, 0.01)
        v["valence"] = st.slider("Valence (Positiveness)", 0.0, 1.0, 0.5, 0.01)
        v["acousticness"] = st.slider("Acousticness", 0.0, 1.0, 0.2, 0.01)
        v["instrumentalness"] = st.slider("Instrumentalness", 0.0, 1.0, 0.0, 0.01)
        v["speechiness"] = st.slider("Speechiness", 0.0, 1.0, 0.07, 0.01)
        v["liveness"] = st.slider("Liveness", 0.0, 1.0, 0.15, 0.01)
        v["loudness"] = st.slider("Loudness (dB)", -40.0, 0.0, -7.0, 0.5)
        v["tempo"] = st.slider("Tempo (BPM)", 40.0, 220.0, 120.0, 1.0)
        v["key"] = st.selectbox("Key (0=C ... 11=B)", list(range(12)), index=5)
        v["mode"] = st.selectbox("Mode (0=Minor, 1=Major)", [0, 1], index=1)
        v["time_signature"] = st.selectbox("Time Signature (beats/bar)", [3, 4, 5, 1], index=1)
        v["explicit"] = int(st.checkbox("Explicit Content"))
        v["duration_ms"] = int(st.slider("Duration (seconds)", 30, 600, 210, 5)) * 1000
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
        st.bar_chart(proba.rename("Probability"), horizontal=True)
        if proba.iloc[0] < 0.45:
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

# ------------------------------------------------------------- BATCH UPLOAD
with tab2:
    st.write("Simulate daily track ingestion: upload a CSV file to classify each track and rank "
             "by hit potential score.")
    st.markdown("**Required columns:** " + ", ".join(AUDIO) +
                "  \n**Optional columns:** explicit, duration_ms, track_name, "
                "artist_followers, artist_popularity, release_year, album_total_tracks, n_artist_genres")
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
            res["needs_editorial_review"] = res["confidence"] < 0.45
            st.dataframe(res, use_container_width=True)
            st.download_button("Download predictions (CSV)", res.to_csv(index=False), "predictions.csv", "text/csv")
