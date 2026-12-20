"""
03_check_merge.py
Zenodo (tracks.csv) ve Maharshipandya (dataset.csv) veri setleri arasındaki
track_id eşleşme oranını analiz eder (iki kaynağın ayrı modellere ayrılma gerekçesi).

Çalıştırma:
  python Kodlar/03_check_merge.py --data-dir C:\\Makine_Ogrenmesi
"""
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--zen-file", default="tracks.csv")
    ap.add_argument("--mp-file", default="dataset.csv")
    a = ap.parse_args()

    d = Path(a.data_dir)
    zen_path = d / a.zen_file
    mp_path = d / a.mp_file

    if not zen_path.exists():
        print(f"HATA: Ana veri seti bulunamadı -> {zen_path}")
        return
    if not mp_path.exists():
        print(f"HATA: İkinci veri seti bulunamadı -> {mp_path}")
        return

    print("1/3: Zenodo ana veri seti okunuyor...")
    zen = pd.read_csv(
        zen_path,
        low_memory=False,
        usecols=["track_id", "popularity", "artist_followers", "artist_popularity", "genres", "album_release_date"],
    )

    print("2/3: Maharshipandya (dataset.csv) veri seti okunuyor...")
    mp = pd.read_csv(mp_path)

    print("3/3: Eşleşme analizi yapılıyor...\n")
    print("-" * 55)
    print(f"Zenodo toplam satır        : {len(zen):,}")
    print(f"MP toplam satır            : {len(mp):,} | Benzersiz track_id: {mp['track_id'].nunique():,}")

    merged = zen.merge(mp[["track_id", "track_genre"]], on="track_id", how="inner")

    unique_matches = merged["track_id"].nunique()
    match_ratio = (unique_matches / mp["track_id"].nunique()) * 100

    print(f"Eşleşen toplam satır       : {len(merged):,}")
    print(f"Eşleşen benzersiz şarkı    : {unique_matches:,} (MP veri setinin %{match_ratio:.1f}'i)")
    print("-" * 55)

    print("\nEşleşen Veri Setinde İlk 15 Müzik Türü (track_genre):")
    print(merged["track_genre"].value_counts().head(15))

    print("\nEşleşen Şarkılarda Popularity Özeti:")
    print(merged.drop_duplicates("track_id")["popularity"].describe())


if __name__ == "__main__":
    main()
