"""
app.py - Spotify Şarkı Karar Destek Sistemi (Streamlit)

Çalıştırma:
  streamlit run Kodlar/app.py

Modeller:
  models/playlist_model_HistGradientBoosting.joblib
  models/hit_model.joblib
  models/spread_model.joblib + models/spread_artist_history.csv + models/song_library.csv.gz
(app.py ile aynı klasördeki veya bir üst klasördeki 'models' dizininden yüklenir;
 MODEL_DIR ortam değişkeni ile değiştirilebilir.)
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

st.set_page_config(
    page_title="Spotify Şarkı Karar Destek Sistemi",
    page_icon="🎧",
    layout="wide",
)

HERE = Path(__file__).resolve().parent
AUDIO = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature",
]
PLAYLIST_FILE = "playlist_model_HistGradientBoosting.joblib"
HIT_FILE = "hit_model.joblib"
SPREAD_FILE = "spread_model.joblib"
ARTIST_FILE = "spread_artist_history.csv"
LIBRARY_FILE = "song_library.csv.gz"
REVIEW_THRESHOLD = 0.45

AYLAR_TR = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
NOTALAR_TR = ["0 (Do)", "1 (Do♯)", "2 (Re)", "3 (Re♯)", "4 (Mi)", "5 (Fa)",
              "6 (Fa♯)", "7 (Sol)", "8 (Sol♯)", "9 (La)", "10 (La♯)", "11 (Si)"]

CAT_TR = {
    "Latin/Dunya": "Latin/Dünya",
    "Chill/Enstrumantal": "Chill/Enstrümantal",
}
SPREAD_NAMES = {
    "Tek ulke": "Tek ülke (1)",
    "Birkac ulke": "Birkaç ülke (2–5)",
    "Yaygin": "Yaygın (6+)",
}
PROFILE_TR = {
    "Yeni sanatci": "Yeni sanatçı",
    "1 ulke": "1 ülke",
    "2-5 ulke": "2–5 ülke",
    "6-20 ulke": "6–20 ülke",
    "21-50 ulke": "21–50 ülke",
    "51+ ulke": "51+ ülke",
}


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
    path = (folder or MODEL_DIR) / name
    return path.stat().st_mtime if path.exists() else None


@st.cache_resource
def load_bundle(name, changed=None):
    path = MODEL_DIR / name
    return joblib.load(path) if path.exists() else None


@st.cache_data
def load_artists(changed=None):
    path = MODEL_DIR / ARTIST_FILE
    if not path.exists():
        return None
    df = pd.read_csv(path, keep_default_na=False)
    return df.sort_values(["prior_countries", "prior_songs"], ascending=False).reset_index(drop=True)


@st.cache_data
def load_library(changed=None):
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


@st.cache_data
def load_csv(name, changed=None):
    path = RESULT_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def build_demo_batch():
    """Toplu Yükleme sekmesi için 12 şarkılık hazır örnek veri seti oluşturur."""
    if library is not None and len(library) >= 12:
        # Çeşitli ülke yayılımı düzeylerinden gerçek şarkılar seç
        s_wide = library[library["n_countries"] >= 20].head(4)
        s_mid = library[library["n_countries"].between(2, 5)].head(4)
        s_one = library[library["n_countries"] == 1].head(4)
        sample = pd.concat([s_wide, s_mid, s_one], ignore_index=True)
        out = pd.DataFrame({
            "track_name": sample["title"],
            "artist_name": sample["first_artist"],
            **{c: sample[c].round(3) if sample[c].dtype.kind == "f" else sample[c] for c in AUDIO},
            "explicit": sample["explicit"].astype(int),
            "duration_ms": sample["duration_ms"].astype(int),
            "n_artists": sample["n_artists"].astype(int),
            "release_month": sample["release_month"].astype(int),
            "release_year": sample["year"].astype(int),
            "album_total_tracks": 12,
            "n_artist_genres": 2,
            "artist_followers": np.where(sample["n_countries"] >= 20, 4_500_000,
                                         np.where(sample["n_countries"] >= 2, 350_000, 28_000)),
            "artist_popularity": np.where(sample["n_countries"] >= 20, 82,
                                          np.where(sample["n_countries"] >= 2, 61, 38)),
        })
        return out
    return pd.DataFrame([
        {"track_name": "Iron Storm", "artist_name": "Yeni Sanatçı", "danceability": 0.28, "energy": 0.96,
         "key": 4, "loudness": -4.1, "mode": 0, "speechiness": 0.09, "acousticness": 0.002,
         "instrumentalness": 0.12, "liveness": 0.22, "valence": 0.18, "tempo": 168.0, "time_signature": 4,
         "explicit": 1, "duration_ms": 245000, "artist_followers": 850000, "artist_popularity": 74,
         "release_year": 2024, "album_total_tracks": 11, "n_artist_genres": 3, "n_artists": 1, "release_month": 5},
        {"track_name": "Midnight Rain Piano", "artist_name": "Yeni Sanatçı", "danceability": 0.34, "energy": 0.11,
         "key": 2, "loudness": -21.5, "mode": 0, "speechiness": 0.03, "acousticness": 0.96,
         "instrumentalness": 0.91, "liveness": 0.10, "valence": 0.14, "tempo": 76.0, "time_signature": 4,
         "explicit": 0, "duration_ms": 192000, "artist_followers": 120000, "artist_popularity": 52,
         "release_year": 2023, "album_total_tracks": 8, "n_artist_genres": 2, "n_artists": 1, "release_month": 11},
    ])


playlist = load_bundle(PLAYLIST_FILE, mtime(PLAYLIST_FILE))
hit = load_bundle(HIT_FILE, mtime(HIT_FILE))
spread = load_bundle(SPREAD_FILE, mtime(SPREAD_FILE))
artists = load_artists(mtime(ARTIST_FILE)) if spread is not None else None
library = load_library(mtime(LIBRARY_FILE))

# ---------------------------------------------------------------- slider durumu
DEFAULTS = {
    "danceability": 0.60, "energy": 0.60, "valence": 0.50, "acousticness": 0.20,
    "instrumentalness": 0.00, "speechiness": 0.07, "liveness": 0.15, "loudness": -7.0,
    "tempo": 120.0, "key": 5, "mode": 1, "time_signature": 4, "explicit": False, "duration_s": 210,
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(f"f_{_k}", _v)
st.session_state.setdefault("spread_n_artists", 1)
st.session_state.setdefault("spread_month", 6)


def apply_song():
    """Seçilen gerçek şarkının ses özelliklerini tüm kaydırıcılara aktarır."""
    label = st.session_state.get("song_pick")
    if library is None or not label:
        return
    r = library.loc[library["label"] == label].iloc[0]
    for c in ["danceability", "energy", "valence", "speechiness", "liveness"]:
        st.session_state[f"f_{c}"] = round(float(np.clip(r[c], 0, 1)), 2)
    for c in ["acousticness", "instrumentalness"]:
        st.session_state[f"f_{c}"] = round(float(np.clip(r[c], 0, 1)), 4)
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
    if artists is not None:
        match = artists.loc[artists["artist_key"] == r["artist_key"], "artist"]
        if len(match):
            st.session_state["spread_mode"] = "Bilinen sanatçı"
            st.session_state["spread_artist"] = match.iat[0]


if playlist is None:
    st.error(f"Playlist modeli bulunamadı: {MODEL_DIR / PLAYLIST_FILE}\n\n"
             "Lütfen önce Kodlar/02_train_playlist.py betiğini çalıştırın.")
    st.stop()


# ---------------------------------------------------------------- tahmin fonksiyonları
def to_explicit(col):
    if not isinstance(col, pd.Series):
        return int(bool(col))
    return col.astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "yes", "evet", "t"]).astype(int)


def norm_artist(s):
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
    classes = [CAT_TR.get(c, c) for c in playlist["classes"]]
    return pd.DataFrame(proba, columns=classes, index=df.index)


def predict_hit(df: pd.DataFrame):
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
    out = pd.Series(np.nan, index=full.index, name="hit_olasiligi")
    out.loc[df.index] = hit["model"].predict_proba(X)[:, 1]
    return out


ARTIST_COLS = ["prior_countries", "prior_songs", "prior_mean_spread", "prior_home"]
NEW_ARTIST = {"prior_countries": 0, "prior_songs": 0, "prior_mean_spread": 0.0, "prior_home": ""}


def predict_spread(df: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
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
    angle = 2 * np.pi * X["release_month"].astype(float) / 12.0
    X["month_sin"] = np.sin(angle)
    X["month_cos"] = np.cos(angle)
    levels = spread.get("home_levels", ["", "Global"])
    home = info["prior_home"].fillna("").where(info["prior_home"].fillna("").isin(levels), "Other")
    for h in levels + ["Other"]:
        X["home_" + (h or "none").replace(" ", "_")] = (home == h).astype(int)
    X = X[spread["features"]]
    return pd.DataFrame(spread["model"].predict_proba(X), columns=spread["classes"], index=df.index)


def spread_decision(probs: pd.DataFrame) -> pd.Series:
    priors = spread.get("priors")
    if not priors:
        return probs.idxmax(axis=1)
    return (probs / pd.Series(priors)[probs.columns]).idxmax(axis=1)


# ---------------------------------------------------------------- üst başlık
st.title("🎧 Spotify Şarkı Karar Destek Sistemi")
st.caption(
    "BİL4011 Makine Öğrenmesi Final Projesi — Yeni yüklenen şarkıları 8 playlist kategorisine yönlendirir, "
    "editöryal önceliklendirme için hit potansiyeli üretir ve gerçek Top 200 listelerine göre uluslararası ülke yayılımını tahmin eder."
)

tab1, tab_spread, tab2, tab3 = st.tabs([
    "🎵 Tek Şarkı Analizi",
    "🌍 Ülke Yayılımı",
    "📂 Toplu Yükleme (CSV)",
    "📊 EDA & Model Sonuçları",
])

# ------------------------------------------------------------- SEKME 1: TEK ŞARKI
with tab1:
    if library is not None:
        st.selectbox(
            "🔎 Gerçek bir şarkıdan başla (isteğe bağlı)",
            library["label"].tolist(),
            index=None,
            key="song_pick",
            on_change=apply_song,
            placeholder=f"2017–2021 Spotify Top 200 listelerine giren {len(library):,} şarkı içinde ara…",
            help="Seçtiğiniz şarkının gerçek Spotify ses özelliklerini aşağıdaki kaydırıcılara yükler. "
                 "Ardından istediğiniz ayarı değiştirip 'peki daha akustik olsaydı?' sorusunu test edebilirsiniz.",
        )
        if st.session_state.get("song_pick"):
            picked = library.loc[library["label"] == st.session_state["song_pick"]].iloc[0]
            st.info(
                f"**{picked['title']}** ({picked['first_artist']}) şarkısının gerçek ses özellikleri yüklendi. "
                f"Gerçekte **{int(picked['n_countries'])} ülkede** Top 200 listesine girmiştir "
                "(not: bu şarkı yayılma modelinin eğitim verisinde yer aldığı için tarafsız bir test örneği değildir)."
            )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Ses Özellikleri")
        v = {}
        v["danceability"] = st.slider("Dans Edilebilirlik (Danceability)", 0.0, 1.0, step=0.01, key="f_danceability")
        v["energy"] = st.slider("Enerji (Energy)", 0.0, 1.0, step=0.01, key="f_energy")
        v["valence"] = st.slider("Pozitiflik / Duygu (Valence)", 0.0, 1.0, step=0.01, key="f_valence")
        v["acousticness"] = st.slider("Akustiklik (Acousticness)", 0.0, 1.0, step=0.0001, format="%.4f", key="f_acousticness")
        v["instrumentalness"] = st.slider("Enstrümantallik (Instrumentalness)", 0.0, 1.0, step=0.0001, format="%.4f", key="f_instrumentalness")
        v["speechiness"] = st.slider("Konuşma Oranı (Speechiness)", 0.0, 1.0, step=0.01, key="f_speechiness")
        v["liveness"] = st.slider("Canlılık / Konser Hissi (Liveness)", 0.0, 1.0, step=0.01, key="f_liveness")
        v["loudness"] = st.slider("Ses Yüksekliği (dB)", -40.0, 0.0, step=0.5, key="f_loudness")
        v["tempo"] = st.slider("Tempo (BPM)", 40.0, 220.0, step=1.0, key="f_tempo")
        v["key"] = st.selectbox("Müzikal Ton (Key)", list(range(12)), format_func=lambda k: NOTALAR_TR[k], key="f_key")
        v["mode"] = st.selectbox("Mod", [0, 1], format_func=lambda m: "Minör (0)" if m == 0 else "Majör (1)", key="f_mode")
        v["time_signature"] = st.selectbox("Ölçü Birimi (vuruş/ölçü)", [3, 4, 5, 1], key="f_time_signature")
        v["explicit"] = int(st.checkbox("Explicit (Yetişkin İçerik)", key="f_explicit"))
        v["duration_ms"] = int(st.slider("Süre (saniye)", 30, 600, step=5, key="f_duration_s")) * 1000

    with c2:
        st.subheader("Sanatçı Metaverisi (Hit Skoru için, isteğe bağlı)")
        use_artist = st.checkbox(
            "Sanatçı metaverisini dahil et",
            value=True,
            disabled=hit is None,
            help="Hit potansiyeli modeli sanatçı takipçi sayısı ve sanatçı popülerliğini kullanır.",
        )
        if hit is None:
            st.info("Hit modeli bulunamadı (Kodlar/04_train_hit.py çalıştırılmalıdır).")
        followers = st.number_input("Sanatçı Takipçi Sayısı", 0, 200_000_000, 50_000, step=1000)
        a_pop = st.slider("Sanatçı Popülerliği (0–100)", 0, 100, 40)
        year = st.slider("Çıkış Yılı", 1950, 2026, 2024)
        album_n = st.slider("Albümdeki Toplam Parça Sayısı", 1, 40, 10)
        n_gen = st.slider("Sanatçı Tür Sayısı", 0, 10, 2)

    row = pd.DataFrame([v])
    if use_artist and hit is not None:
        row = row.assign(
            artist_followers=followers, artist_popularity=a_pop,
            release_year=year, album_total_tracks=album_n, n_artist_genres=n_gen,
        )

    proba = predict_playlist(row).iloc[0].sort_values(ascending=False)
    st.divider()
    r1, r2 = st.columns([3, 2])
    with r1:
        st.subheader("Playlist Yönlendirme Önerisi")
        st.metric("En Olası Kategori", proba.index[0], f"%{proba.iloc[0] * 100:.0f} olasılık")
        st.markdown(
            "**İlk 3 öneri:** "
            + " · ".join(f"{i + 1}. **{name}** (%{p * 100:.0f})" for i, (name, p) in enumerate(proba.head(3).items()))
        )
        st.bar_chart(proba.rename("Olasılık"), horizontal=True)
        if proba.iloc[0] < REVIEW_THRESHOLD:
            st.warning(
                f"⚠️ Düşük model güveni (en yüksek kategori %{REVIEW_THRESHOLD * 100:.0f} eşiğinin altında). "
                "Otomatik yerleştirme yerine **editör incelemesi** önerilir."
            )
    with r2:
        st.subheader("Hit Potansiyeli")
        hp = predict_hit(row)
        if hp is None:
            st.write("Sanatçı metaverisi dahil edilmediği için hesaplanmadı.")
        else:
            p = float(hp.iloc[0])
            st.metric("Hit Olasılığı", f"%{p * 100:.0f}")
            if p >= hit["threshold"]:
                st.success(f"🔥 Yüksek Potansiyel (Eşik ≥ %{hit['threshold'] * 100:.0f}): Editöryal incelemede önceliklendirin.")
            else:
                st.info(f"Standart Akış (Eşik: %{hit['threshold'] * 100:.0f}).")
            st.caption("Not: 'Hit', aynı çıkış yılındaki şarkılar arasında popülerlikte üst %25 dilimi ifade eder.")

# ------------------------------------------------------------- SEKME 2: ÜLKE YAYILIMI
with tab_spread:
    st.subheader("Bu şarkı kaç ülkeye yayılır?")
    st.write(
        "Şarkının Spotify günlük Top 200 listelerinde (68 ülke, 2017–2021) **Tek ülke (1)**, "
        "**Birkaç ülke (2–5)** veya **Yaygın (6+)** düzeylerinden hangisine ulaşacağını tahmin eder."
    )

    # Aktif ses profili özet şeridi (1. sekmeden hangi şarkının geldiğini net gösterir)
    active_song = st.session_state.get("song_pick")
    song_label = f"Seçili şarkı: **{active_song}**" if active_song else "Aktif ses profili: **Manuel ayar (Tek Şarkı sekmesi)**"
    st.info(
        f"🎛️ {song_label}  \n"
        f"Enerji: `{v['energy']:.2f}` · Dans: `{v['danceability']:.2f}` · Akustiklik: `{v['acousticness']:.2f}` · "
        f"Pozitiflik: `{v['valence']:.2f}` · Tempo: `{v['tempo']:.0f} BPM` · Süre: `{v['duration_ms'] // 1000} sn`"
    )

    if spread is None:
        st.warning("Yayılma modeli bulunamadı. Önce 05_prepare_spread.py ve 06_train_spread.py betiklerini çalıştırın.")
    else:
        a1, a2 = st.columns([2, 3])
        with a1:
            mode = st.radio(
                "Sanatçı Profili",
                ["Bilinen sanatçı", "Yeni sanatçı", "Geçmişi elle gir"],
                horizontal=False,
                key="spread_mode",
            )
            if mode == "Bilinen sanatçı" and artists is not None and len(artists):
                name = st.selectbox(
                    "Sanatçı ara (2017–2021 listelerine girenler)",
                    artists["artist"].tolist(),
                    key="spread_artist",
                    help="Geçmiş = sanatçının 2021 sonuna kadar Top 200 listelerine girdiği ülke ve şarkı sayısı.",
                )
                rec = artists.loc[artists["artist"] == name].iloc[0]
                art = {c: rec[c] for c in ARTIST_COLS}
            elif mode == "Geçmişi elle gir":
                n_c = st.slider("Sanatçının daha önce listeye girdiği ülke sayısı", 0, 68, 3)
                art = {
                    "prior_countries": n_c,
                    "prior_songs": st.number_input("Daha önce listeye giren şarkı sayısı", 0, 500, 5),
                    "prior_mean_spread": st.slider("Önceki şarkıların ortalama ülke yayılımı", 0.0, 68.0, 1.5, 0.5),
                }
                if n_c == 0:
                    art["prior_home"] = ""
                elif n_c >= 6:
                    art["prior_home"] = "Global"
                else:
                    markets = [h for h in spread.get("home_levels", []) if h not in ("", "Global")]
                    art["prior_home"] = st.selectbox(
                        "Sanatçının ana pazarı (ev ülkesi)",
                        ["Other"] + markets,
                        help="Sanatçının en çok şarkıyla listeye girdiği ülke. 6+ ülkede listeye girenler otomatik 'Global' sayılır.",
                    )
            else:
                art = dict(NEW_ARTIST)

            n_art = st.number_input("Şarkıdaki sanatçı sayısı (1 = solo, 2+ = düet/feat.)", 1, 10, key="spread_n_artists")
            month = st.selectbox("Çıkış / Listeye giriş ayı", list(range(1, 13)),
                                 format_func=lambda m: AYLAR_TR[m - 1], key="spread_month")
            home_txt = "henüz yok" if not art["prior_home"] else ("Diğer" if art["prior_home"] == "Other" else art["prior_home"])
            st.caption(
                f"Kullanılan sanatçı geçmişi: **{int(art['prior_countries'])} ülke**, "
                f"**{int(art['prior_songs'])} şarkı**, şarkı başına ortalama **{float(art['prior_mean_spread']):.1f} ülke**, "
                f"ana pazar: **{home_txt}**."
            )

        info = pd.DataFrame([{**art, "n_artists": n_art, "release_month": month}])
        sp = predict_spread(pd.DataFrame([v]), info).iloc[0]
        decision = spread_decision(sp.to_frame().T).iat[0]
        with a2:
            st.metric("Tahmin Edilen Yayılım", SPREAD_NAMES[decision], f"%{sp[decision] * 100:.0f} kalibre olasılık")
            sp_disp = sp.rename(index=SPREAD_NAMES).reindex(list(SPREAD_NAMES.values()))
            st.bar_chart(sp_disp.rename("Kalibre Olasılık"), horizontal=True)
            if sp.max() < 0.5:
                st.warning("⚠️ Düşük güven (hiçbir sınıf %50'yi geçmedi). Editör incelemesi önerilir.")
            st.caption(
                "Olasılıklar sigmoid yöntemiyle kalibre edilmiştir: model %70 dediğinde test setinde gerçekten yaklaşık "
                "10 şarkıdan 7'si o sınıfa ulaşır. Karar kuralı nadir sınıfları (2–5 ve 6+ ülke) korumak için "
                "olasılığı sınıf oranına böler; bu yüzden önerilen karar bazen en uzun çubuktan farklı olabilir."
            )

        st.markdown("#### Aynı Şarkı, Farklı Sanatçı (Model Duyarlılık / What-If Analizi)")
        st.caption(
            "Ses özellikleri tamamen sabit kalırken yalnızca sanatçı geçmişi gerçek sanatçı profilleriyle değiştirilir. "
            "Projenin temel bulgusunu canlı gösterir: yayılımı sesten çok sanatçının geçmiş erişimi belirler."
        )
        profiles = pd.DataFrame(spread.get("profiles", [{"profile": "Yeni sanatci", **NEW_ARTIST}]))
        prof_info = profiles[ARTIST_COLS].assign(n_artists=n_art, release_month=month)
        what_if = predict_spread(pd.DataFrame([v] * len(profiles)), prof_info)
        order = [PROFILE_TR.get(str(x), str(x)) for x in profiles["profile"]]
        long = (
            what_if.rename(columns=SPREAD_NAMES)
            .assign(profil=order)
            .melt(id_vars="profil", var_name="Yayılım", value_name="Olasılık")
        )
        st.altair_chart(
            alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("profil:O", sort=order, title="Sanatçının Daha Önce Listeye Girdiği Ülke Sayısı"),
                y=alt.Y("Olasılık:Q", scale=alt.Scale(domain=[0, 1]), title="Kalibre Olasılık"),
                color=alt.Color("Yayılım:N", sort=list(SPREAD_NAMES.values())),
                tooltip=["profil", "Yayılım", alt.Tooltip("Olasılık:Q", format=".1%")],
            ),
            width="stretch",
        )
        st.caption("Not: 2021'den sonra ünlenen sanatçılar veri döneminin dışında kaldığı için yeni sanatçı gibi görünür.")

# ------------------------------------------------------------- SEKME 3: TOPLU YÜKLEME
with tab2:
    st.subheader("Günlük Şarkı Akışı Simülasyonu (Toplu CSV)")
    st.write(
        "Bir CSV dosyası yükleyerek (veya tek tıkla hazır 12 şarkılık demo verisini kullanarak) "
        "tüm şarkıları playlist kategorisine ayırın, hit skoruna göre sıralayın ve editör kuyruğunu inceleyin."
    )

    demo_df = build_demo_batch()
    b1, b2, _ = st.columns([1.4, 1.4, 2.2])
    with b1:
        use_demo = st.button("⚡ Hazır Demo Verisiyle Dene (12 Şarkı)", type="primary", use_container_width=True)
        if use_demo:
            st.session_state["use_demo_batch"] = True
    with b2:
        st.download_button(
            "📥 Örnek CSV İndir (12 Şarkı)",
            demo_df.to_csv(index=False).encode("utf-8"),
            "ornek_sarkilar.csv",
            "text/csv",
            use_container_width=True,
        )

    st.markdown(
        "**Zorunlu sütunlar:** `" + "`, `".join(AUDIO) + "`  \n"
        "**İsteğe bağlı sütunlar:** `track_name`, `explicit`, `duration_ms`, "
        "`artist_followers`, `artist_popularity`, `release_year`, `album_total_tracks`, `n_artist_genres` *(Hit skoru için)*, "
        "`artist_name`, `n_artists`, `release_month` *(Ülke yayılımı için)*"
    )

    up = st.file_uploader("CSV dosyası yükle", type="csv")
    df_in = None
    if up is not None:
        st.session_state["use_demo_batch"] = False
        df_in = pd.read_csv(up)
    elif st.session_state.get("use_demo_batch"):
        df_in = demo_df.copy()
        st.caption("⚡ 12 gerçek şarkıdan oluşan hazır demo paketi çalıştırılıyor.")

    if df_in is not None:
        missing = [c for c in AUDIO if c not in df_in.columns]
        if missing:
            st.error(f"Eksik zorunlu sütunlar: {missing}")
        else:
            df_in = df_in.dropna(subset=AUDIO).reset_index(drop=True)
            probs = predict_playlist(df_in)
            res = pd.DataFrame({
                "Şarkı": df_in.get("track_name", pd.Series(range(len(df_in)))),
                "Playlist Kategorisi": probs.idxmax(axis=1),
                "Playlist Güveni": probs.max(axis=1).round(3),
            })
            if "artist_name" in df_in.columns:
                res.insert(1, "Sanatçı", df_in["artist_name"])

            hp = predict_hit(df_in)
            if hp is not None:
                res["Hit Olasılığı"] = hp.round(3)
                res["Yüksek Potansiyel"] = hp >= hit["threshold"]

            if spread is not None and "artist_name" in df_in.columns and artists is not None:
                hist = artists.assign(k=artists["artist_key"].map(norm_artist)).drop_duplicates("k").set_index("k")
                keys = df_in["artist_name"].fillna("").map(norm_artist)
                info = pd.DataFrame({c: keys.map(hist[c]) for c in ARTIST_COLS}).fillna(NEW_ARTIST)
                info["n_artists"] = pd.to_numeric(df_in.get("n_artists", 1), errors="coerce").fillna(1)
                info["release_month"] = pd.to_numeric(df_in.get("release_month", 6), errors="coerce").fillna(6)
                sp = predict_spread(df_in, info)
                res["Tahmini Yayılım"] = spread_decision(sp).map(SPREAD_NAMES)
                res["6+ Ülke Olasılığı"] = sp["Yaygin"].round(3)
                res["Bilinen Sanatçı"] = keys.isin(hist.index)

            res["Editör İncelemesi"] = res["Playlist Güveni"] < REVIEW_THRESHOLD
            if "Hit Olasılığı" in res.columns:
                res = res.sort_values("Hit Olasılığı", ascending=False)

            # Özet KPI kartları
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Toplam Şarkı", len(res))
            k2.metric("Editör İncelemesi Gereken", int(res["Editör İncelemesi"].sum()))
            if "Yüksek Potansiyel" in res.columns:
                k3.metric("Yüksek Hit Potansiyeli", int(res["Yüksek Potansiyel"].sum()))
            if "Tahmini Yayılım" in res.columns:
                k4.metric("Yaygın (6+ Ülke) Tahmini", int((res["Tahmini Yayılım"] == "Yaygın (6+)").sum()))

            only_review = st.checkbox("Sadece editör incelemesi gerekenleri göster", value=False)
            view = res[res["Editör İncelemesi"]] if only_review else res
            st.dataframe(view, hide_index=True, width="stretch")
            st.download_button(
                "Tahminleri İndir (CSV)",
                res.to_csv(index=False).encode("utf-8"),
                "tahminler.csv",
                "text/csv",
            )

# ------------------------------------------------------------- SEKME 4: EDA & MODEL SONUÇLARI
def show_image(name, caption):
    path = RESULT_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


with tab3:
    st.write(
        "Tüm model skorları, eğitim sırasında **hiç görülmemiş sanatçılardan** oluşan ayrı test setleri üzerinde "
        "ölçülmüştür (`GroupShuffleSplit` + `GroupKFold`). Böylece yeni sanatçılara genellenebilir performans raporlanır."
    )

    eda = load_json("eda_summary.json", mtime("eda_summary.json", RESULT_DIR))
    pm = load_json("playlist_metrics_HistGradientBoosting.json", mtime("playlist_metrics_HistGradientBoosting.json", RESULT_DIR))
    hm = load_json("hit_metrics.json", mtime("hit_metrics.json", RESULT_DIR))
    sm = load_json("spread_metrics.json", mtime("spread_metrics.json", RESULT_DIR))

    # --- BÖLÜM A: KEŞİFSEL VERİ ANALİZİ (EDA) ---
    st.subheader("0. Keşifsel Veri Analizi (EDA) ve Aykırı Değer İncelemesi")
    if eda:
        eda_tbl = pd.DataFrame([
            {
                "Veri Seti": "Playlist (Maharshipandya)",
                "Ham Satır": f"{eda['playlist']['raw_rows']:,}",
                "Temiz Satır": f"{eda['playlist']['clean_rows']:,}",
                "Öne Çıkan Ön İşleme & Aykırı Değer Bulgusu":
                    f"114 tür → 8 kategori; 9.401 belirsiz şarkı ve bozuk 0 ms kayıt atıldı. "
                    f"Süre çarpıklığı {eda['playlist']['iqr_stats']['duration_s']['skewness']} → log1p ile "
                    f"{eda['playlist']['iqr_stats']['log_duration']['skewness']}.",
            },
            {
                "Veri Seti": "Hit (Zenodo)",
                "Ham Satır": f"{eda['hit']['raw_rows']:,}",
                "Temiz Satır": f"{eda['hit']['clean_rows']:,}",
                "Öne Çıkan Ön İşleme & Aykırı Değer Bulgusu":
                    f"popularity = 0 olan {eda['hit']['raw_zero_popularity']:,} şarkı (%{eda['hit']['raw_zero_popularity_pct']}) "
                    f"ve {eda['hit']['raw_invalid_year']} geçersiz yıl atıldı. "
                    f"Takipçi çarpıklığı {eda['hit']['followers_raw_skew']} → log1p ile {eda['hit']['followers_log_skew']}.",
            },
            {
                "Veri Seti": "Ülke Yayılımı (Spotify Charts + Ses)",
                "Ham Satır": "20.321.904 (Top 200)",
                "Temiz Satır": f"{eda['spread']['modeling_2018_2020_rows']:,} (2018–2020)",
                "Öne Çıkan Ön İşleme & Aykırı Değer Bulgusu":
                    f"Global çıkarıldı, 103.015 şarkıdan 39.240'ı sesle eşleşti. "
                    f"Ülke sayısı aşırı sağa çarpık (çarpıklık={eda['spread']['n_countries_stats']['skewness']}, medyan=1) → 3 editöryal sınıf.",
            },
        ])
        st.dataframe(eda_tbl, hide_index=True, width="stretch")

    show_image("eda_class_distributions.png", "Üç görevde hedef değişken ve sınıf dağılımları")
    ec1, ec2 = st.columns(2)
    with ec1:
        show_image("eda_audio_by_category.png", "Playlist kategorilerinin ortalama ses profilleri (neden bazı türler örtüşür?)")
    with ec2:
        show_image("eda_correlation_heatmap.png", "Ses özellikleri Pearson korelasyon matrisi")
    show_image("eda_outliers_distributions.png", "Aykırı değerler ve log1p dönüşümünün çarpıklığa etkisi")

    st.divider()

    # --- BÖLÜM B: GENEL TEST SONUÇLARI TABLOSU ---
    rows = []
    if pm:
        rows.append({
            "Model": "Playlist Yönlendirme (8 sınıf)",
            "Algoritma": pm["model"],
            "Doğruluk": pm["test_accuracy"],
            "Macro F1": pm["test_f1_macro"],
            "Macro Özgüllük": pm["test_specificity_macro"],
            "Referans (Baseline)": f"Çoğunluk sınıfı doğruluk {pm['majority_class_baseline_acc']}",
        })
    if hm:
        full = [r for r in hm["ablation"] if r["ozellik_seti"] == "4_ses_meta_sanatci_tam"
                and r["model"] == "HistGradientBoosting"]
        if full:
            f = full[0]
            rows.append({
                "Model": "Hit Potansiyeli (yılın üst %25'i)",
                "Algoritma": "HistGradientBoosting",
                "Doğruluk": f["accuracy"],
                "Macro F1": f["f1"],
                "Macro Özgüllük": f["specificity"],
                "Referans (Baseline)": f"Rastgele PR-AUC {hm['hit_rate_test']:.3f} (model {f['pr_auc']})",
            })
    if sm:
        rows.append({
            "Model": "Ülke Yayılımı (3 sınıf)",
            "Algoritma": f"{sm['model']} (kalibre)",
            "Doğruluk": sm["test"]["accuracy"],
            "Macro F1": sm["test"]["f1_macro"],
            "Macro Özgüllük": sm["test"]["specificity_macro"],
            "Referans (Baseline)": f"Çoğunluk sınıfı F1 {sm['baseline_majority']['f1_macro']}",
        })
    if rows:
        st.subheader("Özet Test Sonuçları (Görülmemiş Sanatçılar)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Hit modeli ikili sınıflandırma olduğu için F1 ve Özgüllük sütunları validasyonda seçilen eşikteki 'hit' sınıfı değerlerini gösterir.")

    # --- 1. PLAYLIST ---
    st.subheader("1. Playlist Yönlendirme Modeli")
    st.write(
        "Yalnızca ses özellikleri (+ explicit, log süre) kullanılır. 114 Spotify türü 8 playlist kategorisine eşlenmiştir. "
        f"En yüksek kategori olasılığı %{REVIEW_THRESHOLD * 100:.0f}'in altındaysa şarkı editör onayına bırakılır. "
        "Sınırsız derinlikli Random Forest çok yüksek bellek/disk ihtiyacı (tahmini yüzlerce MiB), ölçülen Kompakt RF ise "
        "53,7 MiB boyutu nedeniyle bulut dağıtımında ağır kaldığından CV'de eşdeğer performans sunan **HistGradientBoosting (3,26 MiB)** seçilmiştir. "
        "Test setinde Top-2 doğruluk **%68,0**, Top-3 doğruluk **%80,3**'tür."
    )
    pl_cmp = load_csv("playlist_model_comparison.csv", mtime("playlist_model_comparison.csv", RESULT_DIR))
    if pl_cmp is not None:
        st.markdown("**5-Katlı GroupKFold Model Karşılaştırması (Eğitim Seti):**")
        st.dataframe(pl_cmp, hide_index=True, width="stretch")
    if pm and pm.get("feature_engineering_check"):
        fe = pm["feature_engineering_check"]
        st.caption(
            f"Özellik mühendisliği kontrolü (3-katlı CV): 14 temel özellik Macro F1 = {fe['base_14_features_cv_f1']}, "
            f"+4 etkileşim özelliği = {fe['with_4_interactions_cv_f1']} (fark: {fe['delta']:+.4f}) — "
            "anlamlı kazanç olmadığı için daha sade 14 özellikli model korunmuştur."
        )
    c1, c2 = st.columns(2)
    with c1:
        show_image("playlist_confusion_matrix_HistGradientBoosting.png", "Playlist karışıklık matrisi (satır normalize)")
    with c2:
        show_image("playlist_feature_importance_HistGradientBoosting.png", "Playlist modeli permütasyon özellik önemi")

    # --- 2. HİT ---
    st.subheader("2. Hit Potansiyeli Modeli")
    st.write(
        "Hangi bilgi hit tahminini güçlendiriyor? Ses özellikleri tek başına sınırlı sinyal taşırken asıl sıçrama "
        "sanatçı tanınırlığından gelir. `artist_popularity` değişkeni şarkı popülerliğinden kısmen türetilmiş olabileceği "
        "için son adım kısmi sızıntı uyarısıyla yorumlanmalıdır."
    )
    hit_cmp = load_csv("hit_model_comparison.csv", mtime("hit_model_comparison.csv", RESULT_DIR))
    if hit_cmp is not None:
        st.markdown("**3-Katlı GroupKFold Model Karşılaştırması (Tam Özellik Seti):**")
        st.dataframe(hit_cmp, hide_index=True, width="stretch")
    show_image("hit_ablation.png", "Hit modeli özellik grubu katkısı (Ablation, PR-AUC, 3 model)")

    # --- 3. ÜLKE YAYILIMI ---
    st.subheader("3. Ülke Yayılımı Modeli")
    if sm:
        cov = sm.get("coverage", {})
        st.write(
            f"Spotify günlük Top 200 listeleri (68 ülke, 2017–2021) iki ses özelliği veri setiyle birleştirilmiştir. "
            f"{cov.get('songs', 0):,} şarkıdan {cov.get('matched', 0):,}'ı eşleşmiş; 2018–2020 döneminde listeye ilk kez giren "
            f"**{sm['n_train'] + sm['n_test']:,} şarkı** modellenmiştir. Sanatçı geçmişi yalnızca şarkının ilk liste gününden "
            "önceki verilerden hesaplanır (sıfır sızıntı)."
        )
        sp_cmp = load_csv("spread_model_comparison.csv", mtime("spread_model_comparison.csv", RESULT_DIR))
        if sp_cmp is not None:
            st.markdown("**5-Katlı GroupKFold Model Karşılaştırması (Yayın Öncesi Tam Özellikler):**")
            st.dataframe(sp_cmp, hide_index=True, width="stretch")

        t = sm["temporal"]
        full_t = t.get("4_yayin_oncesi_tam", t["3_ses_gecmis"])
        st.write(
            f"**Zamansal test (2018–2019 eğit, 2020 test):** Sadece ses Macro F1 `{t['1_sadece_ses']['f1_macro']}` → "
            f"Ses + sanatçı geçmişi `{t['3_ses_gecmis']['f1_macro']}` → Tüm yayın öncesi bilgi **`{full_t['f1_macro']}`**."
        )
        if sm.get("feature_gain"):
            names = {
                "(yok: ses + gecmis)": "Ses + sanatçı geçmişi (başlangıç)",
                "sanatci_sayisi": "+ Şarkıdaki sanatçı sayısı (feat./düet)",
                "cikis_ayi": "+ Çıkış / listeye giriş ayı",
                "onceki_ortalama_yayilma": "+ Sanatçının önceki ortalama yayılımı",
                "ev_ulkesi": "+ Sanatçının ana pazarı (ev ülkesi)",
            }
            gain = pd.DataFrame(sm["feature_gain"]).assign(eklenen=lambda g: g["eklenen"].map(names).fillna(g["eklenen"]))
            st.markdown("**Her yeni yayın öncesi bilginin tek başına katkısı (Test Macro F1):**")
            st.dataframe(gain.rename(columns={"eklenen": "Eklenen Bilgi", "f1_macro": "Macro F1", "fark": "Fark"}),
                         hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        show_image("spread_ablation.png", "Hangi bilgi ülke yayılımını açıklar? (Macro F1)")
        show_image("spread_confusion_matrix.png", "Ülke yayılımı karışıklık matrisi (Test)")
    with c2:
        show_image("spread_artist_effect.png", "Aynı ses profili, farklı sanatçı geçmişi")
        show_image("spread_feature_importance.png", "Ülke yayılımı permütasyon özellik önemi")

    if sm and sm.get("calibration"):
        st.subheader("Olasılıklara Güvenebilir miyiz? (Kalibrasyon ve Editör Kuyruğu)")
        cal = sm["calibration"]
        st.write(
            "`class_weight='balanced'` ile eğitilen modeller olasılıkları şişirir. Yayılma modeli ayrı bir eğitim sanatçı "
            "grubunda **sigmoid** yöntemiyle kalibre edilmiştir; böylece Log Loss "
            f"(`{cal['uncalibrated']['log_loss']:.3f} → {cal['calibrated_sigmoid']['log_loss']:.3f}`) ve Brier skoru "
            f"(`{cal['uncalibrated']['brier']:.3f} → {cal['calibrated_sigmoid']['brier']:.3f}`) belirgin biçimde iyileşir."
        )
        tbl = pd.DataFrame({
            "Model": ["Kalibrasyon öncesi", "Kalibrasyon sonrası (dağıtılan)"],
            "Log Loss (düşük iyi)": [cal["uncalibrated"]["log_loss"], cal["calibrated_sigmoid"]["log_loss"]],
            "Brier Skoru (düşük iyi)": [cal["uncalibrated"]["brier"], cal["calibrated_sigmoid"]["brier"]],
            "Kalibrasyon Hatası (ECE)": [cal["uncalibrated"]["ece_top"], cal["calibrated_sigmoid"]["ece_top"]],
            "Macro F1": [cal["uncalibrated"]["f1_macro"], cal["calibrated_sigmoid"]["f1_macro"]],
        })
        st.dataframe(tbl, hide_index=True, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            show_image("spread_calibration.png", "Güvenilirlik eğrisi: köşegene yakınlık = dürüst olasılık")
        with c2:
            show_image("spread_confidence_coverage.png", "Güven eşiğine göre kapsam, doğruluk ve Macro F1 ödünleşimi")
        by_t = {row["esik"]: row for row in sm["confidence_coverage"]}
        t70, t80 = by_t[0.7], by_t[0.8]

        def tr(x):
            return f"{x:.3f}".replace(".", ",")

        st.info(
            "**Kritik bulgu (Doğruluk vs Macro F1):** Güven eşiği **%70** seçildiğinde sistemin otomatik karar verdiği "
            f"şarkı oranı **%{t70['kapsam'] * 100:.0f}**; **bu alt kümede doğruluk %{t70['dogruluk'] * 100:.0f}, "
            f"Macro F1 {tr(t70['f1_macro'])}** (tüm test setinde Macro F1 = {tr(sm['test']['f1_macro'])}). "
            f"Eşik **%80** olduğunda kapsam %{t80['kapsam'] * 100:.0f}, doğruluk %{t80['dogruluk'] * 100:.0f} olur ama "
            f"**Macro F1 {tr(t80['f1_macro'])} değerine düşer** — çünkü %80+ güven neredeyse yalnızca çoğunluk sınıfı "
            "olan *'Tek ülke'* şarkılarında oluşur."
        )

    st.subheader("Sınırlılıklar ve Gelecek Çalışmalar")
    st.markdown(
        "- **Etiket tasarımı:** 114 Spotify türü el yapımı eşleme ile 8 kategoriye indirilmiş; birden fazla kategoriye düşen 9.401 belirsiz şarkı dışlanmıştır.\n"
        "- **Yalnızca ses özellikleri:** Söz, dil ve dinleyici davranışı verisi olmadığı için dil/bölge temelli *Latin/Dünya* sınıfında recall sınırlıdır.\n"
        "- **Hit tanımı:** Satış veya gelir yerine Spotify popülerlik skorunun yıl içi üst %25 dilimine dayalı göreli bir hedeftir.\n"
        "- **Ülke yayılımı kapsamı ve kırpılma:** Yalnızca en az 1 ülkede Top 200'e giren şarkıları kapsar (eşleşme %66 vs %33). "
        "Ayrıca 2020 sonu çıkışlı şarkılar 2021 sonuna kadar daha kısa izlenir (sağdan kırpılma), 2017 başındaki mevcut şarkılar ise ilk liste günüyle karışabilir.\n"
        "- **API kısıtı:** Spotify ses özelliği uç noktaları yeni uygulamalara kapatıldığı için yeni şarkıların ses özellikleri yerel bir ses çıkarıcı veya mevcut şema üzerinden sağlanmalıdır."
    )
