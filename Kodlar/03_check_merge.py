import os
import pandas as pd

# Dosya yolları
ZEN_PATH = r"C:\Makine_Ogrenmesi\tracks.csv"
MP_PATH = r"C:\Makine_Ogrenmesi\dataset.csv"

def main():
    # 1. Dosya varlık kontrolü
    if not os.path.exists(ZEN_PATH):
        print(f"HATA: Ana veri seti bulunamadı -> {ZEN_PATH}")
        return
    if not os.path.exists(MP_PATH):
        print(f"HATA: İkinci veri seti bulunamadı -> {MP_PATH}")
        print("İndirdiğin dataset.csv dosyasını C:\\Makine_Ogrenmesi klasörüne taşıdığından emin ol.")
        return

    print("1/3: Zenodo ana veri seti okunuyor...")
    zen = pd.read_csv(
        ZEN_PATH,
        low_memory=False,
        usecols=["track_id", "popularity", "artist_followers", "artist_popularity", "genres", "album_release_date"]
    )

    print("2/3: Maharshipandya (dataset.csv) veri seti okunuyor...")
    mp = pd.read_csv(MP_PATH)

    print("3/3: Eşleşme analizi yapılıyor...\n")
    print("-" * 55)
    print(f"Zenodo toplam satır        : {len(zen):,}")
    print(f"MP toplam satır            : {len(mp):,} | Benzersiz track_id: {mp['track_id'].nunique():,}")

    # İç birleştirme (Inner Join)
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