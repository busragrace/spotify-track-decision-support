"""
05_prepare_spread.py
"Yayilma" modeli icin veri seti olusturur: bir sarki kac ulkenin Spotify Top 200
listesine girer? Hazir bir etiket yok; etiketi iki kaynagi birlestirerek biz uretiyoruz.

Kaynaklar (Kaggle):
  - Spotify Charts (dhruvildave/spotify-charts)               -> charts.csv (veya .zip)
      2017-2021, 69 bolge, gunluk Top 200 ve Viral 50
  - Spotify 1.2M+ Songs (rodolfofigueroa/spotify-12m-songs)   -> tracks_features.csv
  - Spotify Dataset 1921-2020, 600k+ (yamaerenay/...)         -> tracks_600k.csv
      ikisi de ses ozellikleri icin

Adimlar:
  1) Yalnizca Top 200, "Global" listesi cikarilir (ulke degil).
  2) Sarki = normalize ad + ilk sanatci (ayni sarkinin single/album kimlikleri birlesir).
  3) Etiket: sarkinin girdigi farkli ulke sayisi -> 1 / 2-5 / 6+
  4) Ses ozellikleri once Spotify kimligiyle, olmazsa ad + sanatciyla eslesir.
  5) Sanatci gecmisi (sizintisiz): sarki listeye girmeden ONCE sanatcinin
     ulastigi ulke ve sarki sayisi. Ayni gun haric.
  6) Ilk gun sinyali: sarkinin listeye ilk girdigi gun kac ulkede birden girdi.
  7) Yayin oncesi bilinen ek bilgiler (hepsi sizintisiz, yalnizca onceki listelerden):
       n_artists          : sarkidaki sanatci sayisi (feat. / duet)
       release_month      : listeye ilk girdigi ay (cikis ayina yakin)
       prior_mean_spread  : sanatcinin onceki sarkilarinin ortalama kac ulkeye ulastigi
       prior_home         : o tarihe kadar sanatcinin en cok sarkiyla listeye girdigi ulke
                            ("Global" = zaten 6+ ulkede listeye girmis, bos = hic girmemis)

Ciktilar:
  spread_data.parquet   -> modelleme verisi (yalnizca ses ozelligi bulunan sarkilar)
  artist_history.csv    -> uygulama icin: sanatcinin veri sonundaki (2021-12-31) gecmisi
  song_library.csv.gz   -> uygulama icin: "gercek sarkidan basla" aramasi (ad, sanatci, ses ozellikleri)
  spread_coverage.json  -> eslesme oranlari (raporda kullanmak icin)

Calistirma:
  python 05_prepare_spread.py --data-dir C:\\Makine_Ogrenmesi
"""
import argparse
import ast
import json
import re
import unicodedata
import zipfile
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import pandas as pd

AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "time_signature"]
EXTRA = ["duration_ms", "explicit"]
# Etiket sinirlari: 1 ulke / 2-5 ulke / 6+ ulke
BINS, LABELS = [0, 1, 5, 999], ["Tek ulke", "Birkac ulke", "Yaygin"]


def norm(s):
    """Kucuk harf, Unicode duzeltme, '(feat. X)' eklerini at, bosluklari sadelestir."""
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[\(\[]\s*(feat|ft|with)\b.*?[\)\]]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def first_artist(s):
    """Ses ozelligi dosyalarinda sanatci "['A', 'B']" biciminde metin olarak saklaniyor."""
    try:
        return ast.literal_eval(s)[0]
    except (ValueError, SyntaxError, IndexError, TypeError):
        return s


def open_csv(path: Path, inner: str):
    """CSV'yi dogrudan ya da Kaggle'dan inen zip'in icinden ac (acmadan okumak icin)."""
    if path.suffix == ".zip":
        return zipfile.ZipFile(path).open(inner)
    return open(path, "rb")


def find(d: Path, *names):
    for n in names:
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"{d} icinde bulunamadi: {names}")


def read_charts(path: Path):
    """3.5 GB'lik dosyayi parca parca okuyup (sarki kimligi, ulke) ciftlerine indirger."""
    parts, n_rows, days = [], 0, []
    with open_csv(path, "charts.csv") as f:
        for p in pd.read_csv(f, usecols=["title", "date", "artist", "url", "region", "chart"],
                             dtype=str, chunksize=2_000_000):
            p = p[p["chart"] == "top200"]
            if p.empty:  # dosyanin bazi bolumleri yalnizca Viral 50
                continue
            n_rows += len(p)
            days.append(p[["region", "date"]].drop_duplicates())
            p["id"] = p["url"].str.rsplit("/", n=1).str[-1]
            parts.append(p.groupby(["id", "title", "artist", "region"], dropna=False)
                         .agg(days=("date", "size"), first=("date", "min")).reset_index())
    c = pd.concat(parts)
    region_days = pd.concat(days).drop_duplicates().groupby("region").size()
    return c, n_rows, region_days


def read_features(path: Path, inner: str):
    with open_csv(path, inner) as f:
        a = pd.read_csv(f, usecols=["id", "name", "artists"] + AUDIO + EXTRA)
    a["explicit"] = a["explicit"].astype(str).isin(["1", "True", "true"]).astype(int)
    return a


def history_counts(c: pd.DataFrame, keys, dates, col):
    """Her (sanatci, tarih) icin: sanatcinin o tarihten ONCE ilk kez ulastigi farkli `col` sayisi."""
    first = c.groupby(["artist_key", col])["first"].min()
    sorted_dates = first.groupby(level=0).apply(lambda x: sorted(x)).to_dict()
    return [bisect_left(sorted_dates.get(k, []), d) for k, d in zip(keys, dates)]


def prior_mean_spread(c: pd.DataFrame, keys, dates, prior_songs):
    """Sanatcinin onceki sarkilari, bu tarihe kadar ortalama kac ulkede listeye girmisti?"""
    pairs = c.groupby(["artist_key", "song", "region"])["first"].min()
    by_artist = pairs.groupby(level=0).apply(lambda x: sorted(x)).to_dict()
    n_pairs = [bisect_left(by_artist.get(k, []), d) for k, d in zip(keys, dates)]
    return [p / s if s else 0.0 for p, s in zip(n_pairs, prior_songs)]


def home_from(regions):
    """(sarki, ulke) ciftlerindeki ulkelerden: bos, 'Global' (6+ ulke) ya da en cok sarkili ulke."""
    if not regions:
        return ""
    counts = Counter(regions)
    if len(counts) >= 6:
        return "Global"
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:   # esitlikte alfabetik degil, ilk ulasilan ulke
        return regions[0]
    return top[0][0]


def prior_home(c: pd.DataFrame, keys, dates):
    """Her sarki icin, sanatcinin bu tarihten ONCEKI listelerine gore 'ev' ulkesi."""
    pairs = (c.groupby(["artist_key", "song", "region"])["first"].min().reset_index()
             .sort_values(["artist_key", "first", "region"]))
    by_artist = {k: (g["first"].tolist(), g["region"].tolist()) for k, g in pairs.groupby("artist_key")}
    out = []
    for k, d in zip(keys, dates):
        ds, rs = by_artist.get(k, ([], []))
        out.append(home_from(rs[:bisect_left(ds, d)]))
    return out


def write_song_library(model_df: pd.DataFrame, path: Path):
    """Uygulamadaki sarki aramasi icin kucuk tablo. En cok ulkeye yayilan sarkilar once gelir."""
    lib = model_df.assign(first_artist=model_df["artist"].str.split(", ").str[0])
    lib = lib[["title", "artist", "first_artist", "artist_key", "year", "release_month", "n_artists",
               "n_countries"] + AUDIO + EXTRA]
    lib = lib.sort_values(["n_countries", "title"], ascending=[False, True])
    lib.to_csv(path, index=False, encoding="utf-8", compression="gzip")
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--out-dir", default=None, help="Varsayilan: data-dir")
    a = ap.parse_args()
    d = Path(a.data_dir)
    out = Path(a.out_dir) if a.out_dir else d
    out.mkdir(parents=True, exist_ok=True)

    # --- 1) Listeler ---
    c, n_rows, region_days = read_charts(find(d, "charts.csv", "charts.zip"))
    print(f"[S] Top 200 satiri: {n_rows:,} | bolge (Global dahil): {len(region_days)}")
    short = region_days[region_days < 0.5 * region_days.max()]
    print(f"[S] Verinin yarisindan kisa suren bolgeler: {short.to_dict()}")
    c = c.dropna(subset=["title", "artist", "id"])
    c = c[c["region"] != "Global"].copy()
    c["artist_key"] = c["artist"].str.split(", ").str[0].map(norm)
    c["song"] = c["title"].map(norm) + " | " + c["artist_key"]

    songs = (c.groupby("song")
             .agg(title=("title", "first"), artist=("artist", "first"), artist_key=("artist_key", "first"),
                  n_countries=("region", "nunique"), chart_days=("days", "sum"), first_date=("first", "min"))
             .reset_index())
    print(f"[S] Farkli kimlik: {c['id'].nunique():,} -> farkli sarki: {len(songs):,}")

    # Ilk gun sinyali: sarkinin ilk girdigi gun kac ulkede birden listeye girdi
    sr = c.groupby(["song", "region"], as_index=False)["first"].min()
    sr = sr.merge(songs[["song", "first_date"]], on="song")
    day1 = sr[sr["first"] == sr["first_date"]].groupby("song").size().rename("day1_countries")
    songs = songs.merge(day1, on="song", how="left")

    # --- 2) Ses ozellikleri ---
    feats = pd.concat([
        read_features(find(d, "tracks_600k.csv", "tracks.zip"), "tracks.csv"),
        read_features(find(d, "tracks_features.csv", "spotify-12m-songs.zip", "f12m.zip"),
                      "tracks_features.csv")])
    feats = feats.drop_duplicates("id").dropna(subset=AUDIO + EXTRA)
    feats["song"] = feats["name"].map(norm) + " | " + feats["artists"].map(first_artist).map(norm)
    print(f"[S] Ses ozelligi olan farkli kimlik: {len(feats):,}")

    # --- 3) Eslestirme: once kimlik, sonra ad + sanatci ---
    ids = c.groupby(["id", "song"], as_index=False)["days"].sum()
    by_id = (ids.merge(feats[["id"] + AUDIO + EXTRA], on="id")
             .sort_values("days", ascending=False).drop_duplicates("song"))
    by_id = by_id[["song"] + AUDIO + EXTRA].assign(match="id")
    by_name = feats[~feats["song"].isin(by_id["song"]) & feats["song"].isin(songs["song"])]
    by_name = by_name.drop_duplicates("song")[["song"] + AUDIO + EXTRA].assign(match="name+artist")
    df = songs.merge(pd.concat([by_id, by_name]), on="song", how="left")
    df["matched"] = df["danceability"].notna()
    df["year"] = df["first_date"].str[:4].astype(int)
    df["label"] = pd.cut(df["n_countries"], BINS, labels=LABELS).astype(str)

    cov = {
        "chart_rows_top200": n_rows, "songs": len(df), "matched": int(df["matched"].sum()),
        "matched_by_id": len(by_id), "matched_by_name": len(by_name),
        "match_rate_by_year": df.groupby("year")["matched"].mean().round(3).to_dict(),
        "match_rate_by_label": df.groupby("label")["matched"].mean().round(3).to_dict(),
        "songs_by_label": df["label"].value_counts().to_dict(),
    }
    print("[S] Eslesme:", json.dumps(cov, ensure_ascii=False))

    # --- 4) Sanatci gecmisi (sizintisiz) ---
    df["prior_countries"] = history_counts(c, df["artist_key"], df["first_date"], "region")
    df["prior_songs"] = history_counts(c, df["artist_key"], df["first_date"], "song")
    df["prior_mean_spread"] = prior_mean_spread(c, df["artist_key"], df["first_date"], df["prior_songs"])
    df["prior_home"] = prior_home(c, df["artist_key"], df["first_date"])
    df["n_artists"] = df["artist"].str.count(", ") + 1
    df["release_month"] = df["first_date"].str[5:7].astype(int)

    keep = ["song", "title", "artist", "artist_key", "first_date", "year", "release_month", "n_artists",
            "n_countries", "label", "chart_days", "day1_countries", "prior_countries", "prior_songs",
            "prior_mean_spread", "prior_home", "match"] + AUDIO + EXTRA
    model_df = df.loc[df["matched"], keep].reset_index(drop=True)
    model_df.to_parquet(out / "spread_data.parquet", index=False)
    print(f"[S] Kaydedildi -> {out / 'spread_data.parquet'} ({len(model_df):,} sarki)")
    write_song_library(model_df, out / "song_library.csv.gz")

    # --- 5) Uygulama icin sanatci tablosu: veri sonundaki gecmis ---
    hist = (c.groupby("artist_key")
            .agg(artist=("artist", lambda s: s.str.split(", ").str[0].mode().iat[0]),
                 prior_countries=("region", "nunique"), prior_songs=("song", "nunique"))
            .reset_index())
    pairs = c.groupby("artist_key").apply(lambda g: g[["song", "region"]].drop_duplicates().shape[0])
    hist["prior_mean_spread"] = (hist["artist_key"].map(pairs) / hist["prior_songs"]).round(3)
    hist["prior_home"] = prior_home(c, hist["artist_key"], ["9999-12-31"] * len(hist))
    hist = hist.sort_values("prior_songs", ascending=False)
    hist.to_csv(out / "artist_history.csv", index=False, encoding="utf-8")
    (out / "spread_coverage.json").write_text(json.dumps(cov, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[S] Sanatci tablosu: {len(hist):,} sanatci -> {out / 'artist_history.csv'}")


if __name__ == "__main__":
    main()
