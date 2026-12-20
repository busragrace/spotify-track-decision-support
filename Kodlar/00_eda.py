"""
00_eda.py
Keşifsel Veri Analizi (EDA), eksik değer ve aykırı değer incelemesi.

Üç veri setini (Playlist, Hit, Ülke Yayılımı) ham ve temiz hâlleriyle analiz eder;
BİL4011 Adım 2 (Veri Analizi, Aykırı Değerler, Ön İşleme Gerekçeleri ve Görselleştirme)
için özet istatistikler ve Türkçe grafikler üretir.

Çalıştırma:
  python Kodlar/00_eda.py --data-dir C:\\Makine_Ogrenmesi
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

AUDIO = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature",
]

AUDIO_TR = {
    "danceability": "Dans Edilebilirlik",
    "energy": "Enerji",
    "key": "Ton (Key)",
    "loudness": "Ses Yüksekliği (dB)",
    "mode": "Mod (Majör/Minör)",
    "speechiness": "Konuşma Oranı",
    "acousticness": "Akustiklik",
    "instrumentalness": "Enstrümantallik",
    "liveness": "Canlılık",
    "valence": "Pozitiflik (Valence)",
    "tempo": "Tempo (BPM)",
    "time_signature": "Ölçü Birimi",
    "log_duration": "Log(Süre)",
    "explicit": "Explicit",
}

CAT_DISPLAY = {
    "Pop": "Pop",
    "Rock": "Rock",
    "Metal": "Metal",
    "Dans/Elektronik": "Dans/Elektronik",
    "HipHop/R&B": "HipHop/R&B",
    "Latin/Dunya": "Latin/Dünya",
    "Latin/Dünya": "Latin/Dünya",
    "Akustik/Folk": "Akustik/Folk",
    "Chill/Enstrumantal": "Chill/Enstrümantal",
    "Chill/Enstrümantal": "Chill/Enstrümantal",
}


def iqr_outlier_stats(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())
    return {
        "min": round(float(s.min()), 4),
        "p01": round(float(s.quantile(0.01)), 4),
        "median": round(float(s.median()), 4),
        "p99": round(float(s.quantile(0.99)), 4),
        "max": round(float(s.max()), 4),
        "skewness": round(float(s.skew()), 3),
        "iqr_outlier_count": n_out,
        "iqr_outlier_pct": round(100.0 * n_out / max(len(s), 1), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    a = ap.parse_args()

    d, r = Path(a.data_dir), Path(a.repo_dir)
    res_dir = r / "results"
    res_dir.mkdir(exist_ok=True)

    summary = {}

    # =========================================================================
    # 1) PLAYLIST VERİ SETİ (ham dataset.csv + temiz playlist_data.parquet)
    # =========================================================================
    mp_raw = pd.read_csv(d / "dataset.csv")
    pl_raw_clean = pd.read_parquet(d / "playlist_data.parquet")
    zero_dur_n = int((pl_raw_clean["duration_ms"] <= 0).sum())
    pl = pl_raw_clean[pl_raw_clean["duration_ms"] > 0].reset_index(drop=True)
    pl["category_tr"] = pl["category"].map(CAT_DISPLAY).fillna(pl["category"])
    pl["log_duration"] = np.log1p(pl["duration_ms"])
    pl["explicit_int"] = pl["explicit"].astype(int)

    pl_missing = mp_raw.isna().sum()
    pl_missing = {k: int(v) for k, v in pl_missing.items() if v > 0}
    pl_domain_outliers = {
        "duration_sifir_atildi": zero_dur_n,
        "tempo_sifir": int((pl["tempo"] <= 0).sum()),
        "sure_30sn_alti": int((pl["duration_ms"] < 30_000).sum()),
        "sure_10dk_ustu": int((pl["duration_ms"] > 600_000).sum()),
        "loudness_pozitif_db": int((pl["loudness"] > 0).sum()),
        "time_signature_sifir": int((pl["time_signature"] == 0).sum()),
    }
    summary["playlist"] = {
        "raw_rows": int(len(mp_raw)),
        "raw_unique_track_id": int(mp_raw["track_id"].nunique()),
        "raw_missing_nonzero": pl_missing,
        "clean_rows": int(len(pl)),
        "clean_unique_artists": int(pl["primary_artist"].nunique()),
        "dtypes": {col: str(dt) for col, dt in pl[AUDIO + ["duration_ms", "explicit", "category"]].dtypes.items()},
        "class_counts": pl["category_tr"].value_counts().to_dict(),
        "class_pct": (pl["category_tr"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "domain_outliers": pl_domain_outliers,
        "iqr_stats": {
            "duration_s": iqr_outlier_stats(pl["duration_ms"] / 1000.0),
            "log_duration": iqr_outlier_stats(pl["log_duration"]),
            "tempo": iqr_outlier_stats(pl["tempo"]),
            "loudness": iqr_outlier_stats(pl["loudness"]),
            "speechiness": iqr_outlier_stats(pl["speechiness"]),
            "liveness": iqr_outlier_stats(pl["liveness"]),
        },
    }

    # =========================================================================
    # 2) HİT VERİ SETİ (ham tracks.csv özet + temiz hit_data.parquet)
    # =========================================================================
    hit_raw_cols = ["popularity", "artist_followers", "artist_popularity", "album_release_date", "explicit"]
    hit_raw = pd.read_csv(d / "tracks.csv", usecols=hit_raw_cols, low_memory=False)
    hit = pd.read_parquet(d / "hit_data.parquet")

    raw_years = pd.to_numeric(hit_raw["album_release_date"].astype(str).str[:4], errors="coerce")
    pop_raw_num = pd.to_numeric(hit_raw["popularity"], errors="coerce")
    summary["hit"] = {
        "raw_rows": int(len(hit_raw)),
        "raw_missing": {c: int(hit_raw[c].isna().sum()) for c in hit_raw_cols},
        "raw_invalid_year": int((~raw_years.between(1900, 2025)).sum()),
        "raw_zero_popularity": int((pop_raw_num == 0).sum()),
        "raw_zero_popularity_pct": round(100.0 * float((pop_raw_num == 0).mean()), 2),
        "clean_rows": int(len(hit)),
        "hit_rate_pct": round(100.0 * float(hit["is_hit"].mean()), 2),
        "year_min": int(hit["release_year"].min()),
        "year_max": int(hit["release_year"].max()),
        "followers_raw_skew": round(float(hit["artist_followers"].skew()), 2),
        "followers_log_skew": round(float(hit["log_followers"].skew()), 2),
        "iqr_stats": {
            "artist_followers": iqr_outlier_stats(hit["artist_followers"]),
            "log_followers": iqr_outlier_stats(hit["log_followers"]),
            "popularity": iqr_outlier_stats(hit["popularity"]),
        },
    }

    # =========================================================================
    # 3) ÜLKE YAYILIMI VERİ SETİ (song_library.csv.gz + spread_metrics.json)
    # =========================================================================
    lib = pd.read_csv(r / "models" / "song_library.csv.gz")
    lib_18_20 = lib[lib["year"].between(2018, 2020)].copy()
    lib_18_20["label"] = pd.cut(
        lib_18_20["n_countries"], [0, 1, 5, 999], labels=["Tek ülke (1)", "Birkaç ülke (2-5)", "Yaygın (6+)"]
    )
    summary["spread"] = {
        "matched_all_years": int(len(lib)),
        "modeling_2018_2020_rows": int(len(lib_18_20)),
        "unique_artists_2018_2020": int(lib_18_20["artist_key"].nunique()),
        "n_countries_stats": iqr_outlier_stats(lib_18_20["n_countries"]),
        "class_counts": lib_18_20["label"].value_counts().to_dict(),
        "class_pct": (lib_18_20["label"].value_counts(normalize=True) * 100).round(2).to_dict(),
    }

    (res_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[EDA] Özet kaydedildi -> results/eda_summary.json")

    # =========================================================================
    # GRAFİK 1: Üç Görevde Sınıf & Hedef Dağılımları (eda_class_distributions.png)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # (a) Playlist 8 kategori
    vc_pl = pl["category_tr"].value_counts().sort_values()
    bars = axes[0].barh(vc_pl.index, vc_pl.values, color="#2b8cbe")
    for b, val in zip(bars, vc_pl.values):
        axes[0].text(val + 180, b.get_y() + b.get_height() / 2,
                     f"{val:,} (%{100 * val / len(pl):.1f})", va="center", fontsize=8)
    axes[0].set_xlim(0, vc_pl.max() * 1.32)
    axes[0].set_title(f"1. Playlist Kategorileri ({len(pl):,} şarkı)\nSınıf dengesizliği: %3 – %22")
    axes[0].set_xlabel("Şarkı sayısı")

    # (b) Hit: Ham popülerlikte 0 yığılması
    pop_clean = pop_raw_num.dropna()
    axes[1].hist(pop_clean, bins=40, color="#74a9cf", edgecolor="white", linewidth=0.4)
    zero_pct = 100.0 * (pop_clean == 0).mean()
    axes[1].annotate(
        f"popularity = 0\n({int((pop_clean == 0).sum()):,} şarkı, %{zero_pct:.1f})\nÖn işlemede çıkarıldı",
        xy=(1, (pop_clean == 0).sum()), xytext=(24, (pop_clean == 0).sum() * 0.72),
        arrowprops=dict(arrowstyle="->", color="#cb181d", lw=1.4),
        fontsize=8.5, color="#99000d", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f0", ec="#cb181d", alpha=0.9),
    )
    axes[1].set_title("2. Hit Verisi: Ham Popülerlik Dağılımı\n(Sıfır yığılması ve temizleme gerekçesi)")
    axes[1].set_xlabel("Spotify Popülerlik Skoru (0–100)")
    axes[1].set_ylabel("Şarkı sayısı")

    # (c) Yayılma: Ülke sayısı dağılımı + 3 sınıf
    nc = lib_18_20["n_countries"]
    axes[2].hist(nc, bins=range(1, 70, 2), color="#31a354", edgecolor="white", linewidth=0.4)
    axes[2].axvline(1.5, color="#e6550d", ls="--", lw=1.3)
    axes[2].axvline(5.5, color="#e6550d", ls="--", lw=1.3)
    c_pct = summary["spread"]["class_pct"]
    axes[2].text(
        18, axes[2].get_ylim()[1] * 0.62,
        f"Aşırı sağa çarpık (çarpıklık={nc.skew():.2f})\n"
        f"Medyan = {int(nc.median())} ülke | Maks = {int(nc.max())}\n\n"
        f"Editöryal 3 sınıf:\n"
        f"• Tek ülke (1): %{c_pct['Tek ülke (1)']:.1f}\n"
        f"• Birkaç ülke (2–5): %{c_pct['Birkaç ülke (2-5)']:.1f}\n"
        f"• Yaygın (6+): %{c_pct['Yaygın (6+)']:.1f}",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="#f7fcf5", ec="#31a354", alpha=0.95),
    )
    axes[2].set_title("3. Ülke Yayılımı (2018–2020, 24.825 şarkı)\nRegresyon yerine 3 sınıf gerekçesi")
    axes[2].set_xlabel("Listeye girilen farklı ülke sayısı (Top 200)")
    axes[2].set_ylabel("Şarkı sayısı")

    fig.suptitle("Keşifsel Veri Analizi (EDA): Hedef Değişken ve Sınıf Dağılımları", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(res_dir / "eda_class_distributions.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # GRAFİK 2: Ses Özellikleri Korelasyon Isı Haritası (eda_correlation_heatmap.png)
    # =========================================================================
    corr_cols = AUDIO + ["log_duration", "explicit_int"]
    corr_labels = [AUDIO_TR[c] if c in AUDIO_TR else ("Log(Süre)" if c == "log_duration" else "Explicit")
                   for c in corr_cols]
    corr = pl[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)), corr_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(corr_cols)), corr_labels, fontsize=8.5)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            val = corr.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if abs(val) > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Korelasyonu (r)")
    ax.set_title(f"Ses Özellikleri Korelasyon Matrisi (Playlist Veri Seti, n = {len(pl):,})", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(res_dir / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # GRAFİK 3: Aykırı Değerler ve Log Dönüşümü Gerekçesi (eda_outliers_distributions.png)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))

    # (0,0) Süre: ham vs log1p
    dur_s = pl["duration_ms"] / 1000.0
    axes[0, 0].hist(dur_s.clip(upper=900), bins=50, color="#6baed6", edgecolor="white", linewidth=0.3)
    axes[0, 0].axvline(600, color="#cb181d", ls="--", lw=1.2, label=f"> 10 dk: {pl_domain_outliers['sure_10dk_ustu']:,} şarkı")
    axes[0, 0].axvline(30, color="#e6550d", ls=":", lw=1.2, label=f"< 30 sn: {pl_domain_outliers['sure_30sn_alti']:,} şarkı")
    axes[0, 0].set_title(f"Şarkı Süresi (Ham) – Çarpıklık: {dur_s.skew():.2f}\n(Görsellik için 900 sn üstü kırpıldı; maks={dur_s.max():.0f} sn)")
    axes[0, 0].set_xlabel("Süre (saniye)")
    axes[0, 0].set_ylabel("Şarkı sayısı")
    axes[0, 0].legend(fontsize=8)

    # (0,1) Log(süre)
    axes[0, 1].hist(pl["log_duration"], bins=50, color="#2171b5", edgecolor="white", linewidth=0.3)
    axes[0, 1].set_title(f"log1p(duration_ms) Sonrası – Çarpıklık: {pl['log_duration'].skew():.2f}\n(Simetriğe yakın dağılım)")
    axes[0, 1].set_xlabel("log1p(süre_ms)")
    axes[0, 1].set_ylabel("Şarkı sayısı")

    # (1,0) Sanatçı takipçi sayısı: ham vs log1p (log1p göster + ham çarpıklık notu)
    axes[1, 0].hist(hit["log_followers"], bins=45, color="#fd8d3c", edgecolor="white", linewidth=0.3)
    axes[1, 0].set_title(
        f"Sanatçı Takipçi Sayısı (Hit Verisi, n = {len(hit):,})\n"
        f"Ham çarpıklık = {hit['artist_followers'].skew():.1f}  →  log1p sonrası = {hit['log_followers'].skew():.2f}"
    )
    axes[1, 0].set_xlabel("log1p(sanatçı takipçi sayısı)")
    axes[1, 0].set_ylabel("Şarkı sayısı")

    # (1,1) Tempo & Ses Yüksekliği aykırı değer kutu grafikleri (z-skoru / normalize karşılaştırma yerine yan yana)
    box_cols = ["tempo", "loudness", "speechiness", "liveness"]
    box_labels = [
        f"Tempo\n(%{summary['playlist']['iqr_stats']['tempo']['iqr_outlier_pct']:.1f} aykırı)",
        f"Ses Yük.\n(%{summary['playlist']['iqr_stats']['loudness']['iqr_outlier_pct']:.1f} aykırı)",
        f"Konuşma\n(%{summary['playlist']['iqr_stats']['speechiness']['iqr_outlier_pct']:.1f} aykırı)",
        f"Canlılık\n(%{summary['playlist']['iqr_stats']['liveness']['iqr_outlier_pct']:.1f} aykırı)",
    ]
    z_data = [(pl[c] - pl[c].median()) / max(pl[c].quantile(0.75) - pl[c].quantile(0.25), 1e-6) for c in box_cols]
    bp = axes[1, 1].boxplot(z_data, tick_labels=box_labels, showfliers=True,
                            flierprops=dict(marker=".", markersize=2, alpha=0.2, markerfacecolor="#cb181d", markeredgecolor="none"),
                            patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#bdd7e7")
    axes[1, 1].set_ylim(-6, 10)
    axes[1, 1].axhline(0, color="gray", lw=0.7, ls="--")
    axes[1, 1].set_title("Seçili Özelliklerde Aykırı Değerler (Robust Ölçek: (x - medyan) / IQR)")
    axes[1, 1].set_ylabel("IQR cinsinden medyan uzaklığı")

    fig.suptitle("Aykırı Değer (Outlier) ve Dağılım Analizi – Log Dönüşümü Gerekçesi", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(res_dir / "eda_outliers_distributions.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # GRAFİK 4: Kategorilere Göre Ses Profili (eda_audio_by_category.png)
    # =========================================================================
    prof_cols = ["energy", "acousticness", "instrumentalness", "danceability", "valence", "speechiness", "loudness"]
    prof_labels = [AUDIO_TR[c] for c in prof_cols]
    # Görsel karşılaştırma için 0-1 ölçekli z-skoru (sütun bazlı standartlaştırma)
    means = pl.groupby("category_tr")[prof_cols].mean()
    order = ["Metal", "Dans/Elektronik", "HipHop/R&B", "Pop", "Latin/Dünya", "Rock", "Akustik/Folk", "Chill/Enstrümantal"]
    means = means.reindex([o for o in order if o in means.index])
    z_means = (means - means.mean()) / means.std()

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    im = ax.imshow(z_means, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(prof_cols)), prof_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(means)), means.index, fontsize=9.5)
    for i in range(len(means)):
        for j in range(len(prof_cols)):
            raw_v = means.iloc[i, j]
            z_v = z_means.iloc[i, j]
            txt = f"{raw_v:.1f}" if prof_cols[j] == "loudness" else f"{raw_v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if z_v > 0.6 else "black", fontweight="bold" if abs(z_v) > 1.0 else "normal")
    fig.colorbar(im, ax=ax, label="Kategoriler arası göreli düzey (z-skoru)")
    ax.set_title(
        "Playlist Kategorilerinin Ortalama Ses Profilleri\n"
        "(Metal ve Chill/Enstrümantal belirgin ayrışırken Pop, Rock ve Latin/Dünya örtüşüyor)",
        fontsize=10.5, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(res_dir / "eda_audio_by_category.png", dpi=150)
    plt.close(fig)

    print("[EDA] 4 grafik kaydedildi -> results/eda_*.png")
    print(json.dumps({
        "playlist_clean": summary["playlist"]["clean_rows"],
        "playlist_domain_outliers": pl_domain_outliers,
        "hit_raw_zero_pop_pct": summary["hit"]["raw_zero_popularity_pct"],
        "spread_skew": summary["spread"]["n_countries_stats"]["skewness"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
