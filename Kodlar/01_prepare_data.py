"""
01_prepare_data.py
Iki veri setinden modelleme icin temiz Parquet dosyalari uretir.

  A) playlist_data.parquet : maharshipandya (dataset.csv) -> playlist kategorisi modeli
  C) hit_data.parquet      : Zenodo (tracks.csv)          -> hit potansiyeli modeli

Calistirma (Windows):
  python 01_prepare_data.py
Baska bir klasor/dosya adi icin:
  python 01_prepare_data.py --data-dir D:\\veri --mp-file dataset.csv --zen-file tracks.csv
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1) PLAYLIST KATEGORI SEMASI (kendi tasarimin: istedigin gibi degistir)
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Pop": ["pop", "indie-pop", "power-pop", "synth-pop", "k-pop", "j-pop",
            "cantopop", "mandopop", "pop-film", "j-idol", "happy", "romance", "anime"],
    "Rock": ["rock", "alt-rock", "alternative", "indie", "grunge", "psych-rock",
             "rock-n-roll", "rockabilly", "hard-rock", "punk-rock", "punk",
             "emo", "goth", "j-rock", "guitar", "british", "ska"],
    "Metal": ["metal", "heavy-metal", "black-metal", "death-metal",
              "grindcore", "metalcore", "hardcore", "industrial"],
    "Dans/Elektronik": ["edm", "electro", "electronic", "house", "deep-house",
                        "chicago-house", "progressive-house", "techno",
                        "minimal-techno", "detroit-techno", "trance", "dubstep",
                        "drum-and-bass", "breakbeat", "hardstyle", "idm", "club",
                        "dance", "j-dance", "garage", "disco", "party"],
    "HipHop/R&B": ["hip-hop", "r-n-b", "soul", "funk", "groove"],
    "Latin/Dünya": ["latin", "latino", "salsa", "samba", "tango", "forro",
                    "pagode", "sertanejo", "mpb", "brazil", "spanish", "reggaeton",
                    "afrobeat", "indian", "iranian", "turkish", "malay", "french",
                    "german", "swedish", "world-music", "reggae", "dancehall", "dub"],
    "Akustik/Folk": ["acoustic", "folk", "country", "bluegrass", "honky-tonk",
                     "singer-songwriter", "songwriter", "gospel"],
    "Chill/Enstrümantal": ["ambient", "chill", "sleep", "study", "new-age",
                           "piano", "trip-hop", "classical", "opera", "jazz",
                           "blues", "sad"],
}
# Bilerek disarida birakilan turler: muzik stilinden cok icerik tipi
# (cocuk, komedi, film muzikali). Raporda tasarim karari olarak belirt.
EXCLUDED_GENRES = ["children", "kids", "comedy", "disney", "show-tunes"]

GENRE_TO_CAT = {g: c for c, gs in CATEGORIES.items() for g in gs}

AUDIO_FEATURES = ["danceability", "energy", "key", "loudness", "mode",
                  "speechiness", "acousticness", "instrumentalness",
                  "liveness", "valence", "tempo", "time_signature"]


def prepare_playlist(mp_path: Path, out_path: Path) -> pd.DataFrame:
    df = pd.read_csv(mp_path)
    print(f"[A] Ham satir: {len(df):,} | benzersiz track_id: {df['track_id'].nunique():,}")

    df["category"] = df["track_genre"].map(GENRE_TO_CAT)
    unmapped = sorted(df.loc[df["category"].isna(), "track_genre"].unique())
    unexpected = sorted(set(unmapped) - set(EXCLUDED_GENRES))
    print(f"[A] Bilerek dislanan turler: {sorted(set(unmapped) & set(EXCLUDED_GENRES))}")
    if unexpected:
        print(f"[A] UYARI - kategoriye atanmamis turler (semayi guncelle): {unexpected}")
    df = df.dropna(subset=["category"])

    # Ayni sarki birden fazla KATEGORIYE dusuyorsa belirsiz etiket: cikar
    n_cat = df.groupby("track_id")["category"].nunique()
    ambiguous = n_cat[n_cat > 1].index
    print(f"[A] Birden fazla kategoriye giren sarki (atilacak): {len(ambiguous):,}")
    df = df[~df["track_id"].isin(ambiguous)]

    # Ayni sarki ayni kategoride farkli turlerle tekrar -> tek kayit
    df = df.drop_duplicates("track_id")
    # Ayni sarki-sanatci cifti farkli track_id (single/album) ile gelebilir
    before = len(df)
    df = df.drop_duplicates(subset=["track_name", "artists"])
    print(f"[A] Ayni ad+sanatci tekrari atildi: {before - len(df):,}")

    df["primary_artist"] = df["artists"].fillna("").str.split(";").str[0].str.strip()
    keep = (["track_id", "track_name", "artists", "primary_artist", "popularity",
             "duration_ms", "explicit", "track_genre", "category"] + AUDIO_FEATURES)
    df = df[keep].dropna(subset=AUDIO_FEATURES).reset_index(drop=True)
    # Bozuk 0 ms süreli kayıtları temizle
    zero_dur = (df["duration_ms"] <= 0).sum()
    if zero_dur:
        print(f"[A] Bozuk duration_ms <= 0 kayıt atıldı: {zero_dur}")
        df = df[df["duration_ms"] > 0].reset_index(drop=True)

    print(f"[A] Temiz sarki sayisi: {len(df):,}")
    print(df["category"].value_counts().to_string())
    df.to_parquet(out_path, index=False)
    print(f"[A] Kaydedildi -> {out_path}\n")
    return df


# ---------------------------------------------------------------------------
# 2) HIT VERISI (Zenodo)
# ---------------------------------------------------------------------------
ZEN_COLS = ["track_id", "name", "popularity", "artist_followers", "artist_popularity",
            "album_total_tracks", "explicit", "album_release_date", "genres"] + AUDIO_FEATURES


def _n_genres(s):
    """'genres' sutunu metin olarak saklanmis liste: eleman sayisini ver."""
    if not isinstance(s, str) or s.strip() in ("", "[]"):
        return 0
    try:
        return len(ast.literal_eval(s))
    except (ValueError, SyntaxError):
        return 0


def prepare_hit(zen_path: Path, out_path: Path, hit_quantile: float = 0.75,
                drop_zero_popularity: bool = True) -> pd.DataFrame:
    df = pd.read_csv(zen_path, usecols=lambda c: c in ZEN_COLS, low_memory=False)
    print(f"[C] Ham satir: {len(df):,}")

    # 'explicit' karisik tipte geliyor (bool + metin): duzelt
    df["explicit"] = (df["explicit"].astype(str).str.strip().str.lower()
                      .map({"true": 1, "false": 0}))

    # Cikis yili (tarih bazen sadece 'YYYY' veya 'YYYY-MM')
    df["release_year"] = pd.to_numeric(df["album_release_date"].astype(str).str[:4],
                                       errors="coerce")
    df["n_artist_genres"] = df["genres"].apply(_n_genres)
    df["has_artist_genre"] = (df["n_artist_genres"] > 0).astype(int)

    need = ["popularity", "artist_followers", "artist_popularity", "release_year"] + AUDIO_FEATURES
    df = df.dropna(subset=need + ["explicit"])
    print(f"[C] Eksik degerler atildiktan sonra: {len(df):,}")

    # Bozuk tarihler (ornegin yil 0): makul olmayan yillari at
    bad = ~df["release_year"].between(1900, 2025)
    print(f"[C] Gecersiz cikis yili (1900-2025 disi) atildi: {bad.sum():,}")
    df = df[~bad]

    if drop_zero_popularity:
        n0 = (df["popularity"] == 0).sum()
        df = df[df["popularity"] > 0]
        print(f"[C] popularity == 0 olan sarki atildi: {n0:,} "
              f"(yeni/dinlenmemis sarkilari 'hit degil' saymamak icin)")

    # Hit etiketi: ayni cikis yilindaki sarkilar arasinda ust %25
    # (eski ve yeni sarkilar ayni esikle kiyaslanmaz)
    thr = df.groupby("release_year")["popularity"].transform(lambda s: s.quantile(hit_quantile))
    df["is_hit"] = (df["popularity"] >= thr).astype(int)
    df["log_followers"] = np.log1p(df["artist_followers"])

    df["release_year"] = df["release_year"].astype(int)
    print(f"[C] Hit orani: {df['is_hit'].mean():.3f}")
    print(f"[C] Yil araligi: {df['release_year'].min()} - {df['release_year'].max()}")
    df.to_parquet(out_path, index=False)
    print(f"[C] Kaydedildi -> {out_path}\n")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--mp-file", default="dataset.csv")
    ap.add_argument("--zen-file", default="tracks.csv")
    ap.add_argument("--out-dir", default=None, help="Varsayilan: data-dir")
    a = ap.parse_args()

    d = Path(a.data_dir)
    out = Path(a.out_dir) if a.out_dir else d
    out.mkdir(parents=True, exist_ok=True)

    prepare_playlist(d / a.mp_file, out / "playlist_data.parquet")
    prepare_hit(d / a.zen_file, out / "hit_data.parquet")


if __name__ == "__main__":
    main()
