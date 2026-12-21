"""
06_train_spread.py
"Ülke Yayılımı" modeli (3 sınıflı sınıflandırma): şarkı tek ülkede mi kalır (1),
birkaç ülkeye mi yayılır (2-5), yoksa yaygın biçimde mi (6+) listeye girer?

Hit modelinden farkı: etiket Spotify'ın popularity skoru değil, gerçek liste verisi
(68 ülkenin günlük Top 200 listesi). Bu yüzden "başarı sesten çok sanatçıya bağlı"
bulgusunu ikinci ve bağımsız bir kaynakla sınar.

Düzeltilen metodolojik ayrıntılar:
- Sızıntı önleme: `home_levels` ve `priors` değerlendirme aşamasında YALNIZCA eğitim
  seti (`tr_df`) üzerinden hesaplanır (test seti hiç görülmez).
- Nominal ve döngüsel kodlama: LogisticRegression için `key` ve `time_signature`
  OneHotEncoder, `release_month` ise döngüsel (sin/cos) olarak kodlanır.
- Model duyarlılık ("aynı şarkı, farklı sanatçı" what-if) grafiği test setini HİÇ GÖRMEMİŞ
  kalibre model (`cal_model`) ile çizilir.
- Güven-kapsam grafiğinde hem Doğruluk hem Macro F1 birlikte gösterilir.
- Zamansal testte `home_levels` yalnızca geçmiş yıllardan (2018-2019) hesaplanır.

Çıktılar: models/spread_model.joblib, results/spread_metrics.json, results/spread_*.csv|png
(README'deki ve uygulamadaki tüm yayılma sayıları bu tek çalıştırmadan gelir).

Çalıştırma:
  python Kodlar/06_train_spread.py --data-dir C:\\Makine_Ogrenmesi
Hızlı deneme:
  python Kodlar/06_train_spread.py --quick
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
LABELS = ["Tek ulke", "Birkac ulke", "Yaygin"]
LABELS_TR = {"Tek ulke": "Tek ülke (1)", "Birkac ulke": "Birkaç ülke (2–5)", "Yaygin": "Yaygın (6+)"}
AUDIO = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "time_signature", "explicit", "log_duration",
]
CAT_COLS = ["key", "time_signature"]
HISTORY = ["log_prior_countries", "log_prior_songs"]
SET_TR = {
    "1_sadece_ses": "1. Sadece ses", "2_sanatci_gecmisi": "2. Sadece sanatçı geçmişi",
    "3_ses_gecmis": "3. Ses + sanatçı geçmişi", "4_yayin_oncesi_tam": "4. + Yayın öncesi ek bilgi",
    "5_erken_uyari": "5. + İlk gün listesi (Erken uyarı)",
}
FEATURE_TR = {
    "danceability": "Dans edilebilirlik", "energy": "Enerji", "key": "Ton", "loudness": "Ses yüksekliği",
    "mode": "Mod (majör/minör)", "speechiness": "Konuşma oranı", "acousticness": "Akustiklik",
    "instrumentalness": "Enstrümantallik", "liveness": "Canlılık", "valence": "Pozitiflik", "tempo": "Tempo",
    "time_signature": "Ölçü birimi", "explicit": "Explicit", "log_duration": "Süre (log)",
    "log_prior_countries": "Önceki ülke sayısı (log)", "log_prior_songs": "Önceki şarkı sayısı (log)",
    "log_prior_mean_spread": "Önceki ortalama yayılım (log)", "n_artists": "Şarkıdaki sanatçı sayısı",
}
CANDIDATE_SETS = ["3_ses_gecmis", "4_yayin_oncesi_tam"]
MIN_HOME_SONGS = 300


def specificity_macro(cm):
    out = []
    for i in range(cm.shape[0]):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        out.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return float(np.nanmean(out))


def scores(y, pred):
    cm = confusion_matrix(y, pred, labels=LABELS)
    return {k: float(round(v, 4)) for k, v in {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "specificity_macro": specificity_macro(cm),
        "f1_macro": f1_score(y, pred, average="macro"),
    }.items()}


def prob_scores(y, proba, classes):
    Y = np.stack([(np.asarray(y) == c).astype(float) for c in classes], axis=1)
    brier = float(np.mean(np.sum((proba - Y) ** 2, axis=1)))
    conf = proba.max(axis=1)
    hit = (np.asarray(classes)[proba.argmax(axis=1)] == np.asarray(y)).astype(float)
    bins = np.clip((conf * 10).astype(int), 0, 9)
    ece = float(sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                    for b in range(10) if (bins == b).any()))
    return {
        "log_loss": round(float(log_loss(y, proba, labels=classes)), 4),
        "brier": round(brier, 4),
        "ece_top": round(ece, 4),
    }


def balanced_decision(proba, classes, priors):
    w = np.array([priors[c] for c in classes])
    return np.asarray(classes)[(proba / w).argmax(axis=1)]


def home_col(h):
    return "home_" + (h or "none").replace(" ", "_")


def compute_home_levels(df: pd.DataFrame):
    """Yalnızca verilen alt kümeden (eğitim seti) ev ülkesi seviyelerini çıkarır."""
    counts = df["prior_home"].fillna("").value_counts()
    levels = sorted([h for h, n in counts.items() if n >= MIN_HOME_SONGS and h not in ("", "Global")])
    return ["", "Global"] + levels


def add_features(df: pd.DataFrame, home_levels):
    df = df.copy()
    df["explicit"] = df["explicit"].astype(int)
    df["log_duration"] = np.log1p(df["duration_ms"])
    df["log_prior_countries"] = np.log1p(df["prior_countries"])
    df["log_prior_songs"] = np.log1p(df["prior_songs"])
    df["log_prior_mean_spread"] = np.log1p(df["prior_mean_spread"])
    # Döngüsel ay kodlaması (Aralık ile Ocak komşu)
    angle = 2 * np.pi * df["release_month"].astype(float) / 12.0
    df["month_sin"] = np.sin(angle)
    df["month_cos"] = np.cos(angle)
    home = df["prior_home"].fillna("").where(df["prior_home"].fillna("").isin(home_levels), "Other")
    for h in home_levels + ["Other"]:
        df[home_col(h)] = (home == h).astype(int)
    return df


def get_models(n_jobs, feats=None):
    cat = [c for c in CAT_COLS if feats is None or c in feats]
    num = [c for c in (feats or AUDIO) if c not in cat]
    lr_pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return {
        "LogisticRegression": Pipeline([
            ("pre", lr_pre),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=n_jobs, random_state=SEED
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", categorical_features=cat, random_state=SEED
        ),
    }


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=LABELS)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    disp = [LABELS_TR[l] for l in LABELS]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(3), disp)
    ax.set_yticks(range(3), disp)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9.5)
    ax.set_xlabel("Tahmin Edilen Sınıf")
    ax.set_ylabel("Gerçek Sınıf")
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Satır Oranı")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tr_num(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def plot_ablation(ab, baseline_f1, deploy_set, path):
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    names = [SET_TR[k] + (" (Dağıtılan)" if k == deploy_set else "") for k in ab["ozellik_seti"]]
    ax.barh(names, ab["f1_macro"], color=["#c6dbef", "#9ecae1", "#6baed6", "#2171b5", "#08306b"])
    ax.axvline(baseline_f1, color="#cb181d", ls="--", lw=1.4, label=f"Çoğunluk sınıfı baseline ({baseline_f1:.3f})")
    for i, (k, v) in enumerate(zip(ab["ozellik_seti"], ab["f1_macro"])):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold" if k == deploy_set else "normal")
    ax.set_xlim(0, 0.92)
    ax.set_xlabel("Macro F1 (Test – Görülmemiş Sanatçılar)")
    ax.set_title("Hangi Bilgi Şarkının Kaç Ülkeye Yayılacağını Açıklar?", fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(yt, p_raw, p_cal, classes, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, c in zip(axes, LABELS):
        i = classes.index(c)
        for p, lab, st in [(p_raw[:, i], "Kalibrasyon öncesi", "s--"), (p_cal[:, i], "Kalibre (sigmoid)", "o-")]:
            q = pd.qcut(p, 10, duplicates="drop")
            g = pd.DataFrame({"p": p, "y": yt == c, "b": q}).groupby("b", observed=True).mean()
            ax.plot(g["p"], g["y"], st, label=lab)
        ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
        ax.set_title(LABELS_TR[c])
        ax.set_xlabel("Modelin Verdiği Olasılık")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Gerçekleşme Oranı")
    axes[0].legend()
    fig.suptitle("Güvenilirlik Eğrisi: Çizgi Köşegene Ne Kadar Yakınsa Olasılıklar O Kadar Doğru",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(cov_df, path):
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(cov_df["kapsam"], cov_df["dogruluk"], "o-", color="#2171b5", lw=2, label="Doğruluk (Accuracy)")
    ax.plot(cov_df["kapsam"], cov_df["f1_macro"], "s--", color="#e6550d", lw=2, label="Macro F1 (sınıf dengeli)")
    for _, row in cov_df.iterrows():
        if row["esik"] in (0.0, 0.5, 0.7, 0.8, 0.9):
            ax.annotate(f"≥%{row['esik'] * 100:.0f}", (row["kapsam"], row["dogruluk"]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color="#08519c")
    by_t = cov_df.set_index("esik")
    if {0.7, 0.8} <= set(by_t.index):
        a, b = by_t.loc[0.7], by_t.loc[0.8]
        ax.annotate(f"≥%70 eşiği dengeli seçim:\nKapsam %{a['kapsam'] * 100:.0f} | Doğruluk %{a['dogruluk'] * 100:.0f}\n"
                    f"Macro F1 = {tr_num(a['f1_macro'])}", (a["kapsam"], a["f1_macro"]), xytext=(0.62, 0.43),
                    fontsize=8, bbox={"boxstyle": "round", "fc": "#edf8e9", "ec": "#238b45"},
                    arrowprops={"arrowstyle": "->", "color": "#238b45"})
        ax.annotate(f"≥%80'de Macro F1 düşer ({tr_num(b['f1_macro'], 2)}):\nBu eşiği neredeyse yalnızca 'Tek ülke' aşar",
                    (b["kapsam"], b["f1_macro"]), xytext=(0.15, 0.56), fontsize=8, color="#a50f15",
                    bbox={"boxstyle": "round", "fc": "#fff5f0", "ec": "#cb181d"},
                    arrowprops={"arrowstyle": "->", "color": "#cb181d"})
    ax.set_xlim(0.1, 1.06)
    ax.set_ylim(0.18, 1.04)
    ax.set_xlabel("Otomatik Karar Verilen Şarkı Oranı (Kapsam)")
    ax.set_ylabel("Performans Skoru")
    ax.set_title("Güven Eşiğine Göre Kapsam, Doğruluk ve Macro F1 Ödünleşimi\n"
                 "(Eşik altındaki şarkılar editör incelemesine bırakılır)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_artist_effect(curve, path):
    cdf = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for c, st, col in [("Yaygin", "o-", "#238b45"), ("Birkac ulke", "^-", "#fd8d3c"), ("Tek ulke", "s--", "#2171b5")]:
        ax.plot(cdf["profile"], cdf[c], st, color=col, lw=2, label=LABELS_TR[c])
    ax.set_xlabel("Sanatçının Daha Önce Listeye Girdiği Ülke Sayısı (Gerçek Sanatçı Profilleri)")
    ax.set_ylabel("Ortalama Olasılık (Kalibre)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    ax.set_title("Aynı Ses Profili, Farklı Sanatçı Geçmişi – Duyarlılık (What-If) Analizi", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(imp, new_feats, home_cols, path):
    """Ay (sin + cos) ve ev ülkesi sütunları tek bilgi oldukları için toplanarak gösterilir."""
    month = ["month_sin", "month_cos"]
    parts = {"Çıkış ayı (toplam)": imp[month].sum(), "Ev ülkesi (toplam)": imp[home_cols].sum()}
    single = imp.drop(month + home_cols)
    color = {FEATURE_TR[f]: "#2171b5" if f in HISTORY else "#fd8d3c" if f in new_feats else "#9ecae1" for f in single.index}
    single.index = [FEATURE_TR[f] for f in single.index]
    allv = pd.concat([single, pd.Series(parts)]).sort_values()
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    allv.plot.barh(ax=ax, color=[color.get(f, "#fd8d3c") for f in allv.index])
    ax.set_xlabel("Macro F1 Düşüşü (Permütasyon Önemi)")
    ax.set_title("Ülke Yayılımı Özellik Önemi", fontsize=11, fontweight="bold")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#2171b5", "#fd8d3c", "#9ecae1")],
              labels=["Sanatçı geçmişi", "Yayın öncesi ek bilgi", "Ses özellikleri"], loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def artist_profiles(hist: pd.DataFrame, home_levels):
    buckets = [
        ("Yeni sanatçı", 0, 0), ("1 ülke", 1, 1), ("2–5 ülke", 2, 5),
        ("6–20 ülke", 6, 20), ("21–50 ülke", 21, 50), ("51+ ülke", 51, 999),
    ]
    rows = []
    for name, lo, hi in buckets:
        if hi == 0:
            rows.append({"profile": name, "prior_countries": 0, "prior_songs": 0,
                         "prior_mean_spread": 0.0, "prior_home": ""})
            continue
        g = hist[hist["prior_countries"].between(lo, hi)]
        home = g["prior_home"].mode().iat[0] if len(g) else ""
        rows.append({
            "profile": name,
            "prior_countries": int(g["prior_countries"].median()),
            "prior_songs": int(g["prior_songs"].median()),
            "prior_mean_spread": float(g["prior_mean_spread"].median()),
            "prior_home": home if home in home_levels else "Other",
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-iter", type=int, default=12)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    d, r = Path(a.data_dir), Path(a.repo_dir)
    (r / "models").mkdir(exist_ok=True)
    (r / "results").mkdir(exist_ok=True)

    raw_df = pd.read_parquet(d / "spread_data.parquet")
    raw_df = raw_df[raw_df["year"].between(2018, 2020)].reset_index(drop=True)
    if a.quick:
        raw_df = raw_df.sample(min(len(raw_df), 3000), random_state=SEED).reset_index(drop=True)

    y_all, groups_all = raw_df["label"], raw_df["artist_key"]

    # --- 1) ÖNCE sanatçıya göre eğitim / test ayrımı (sıfır sızıntı!) ---
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(raw_df, y_all, groups_all))
    tr_raw, te_raw = raw_df.iloc[tr].reset_index(drop=True), raw_df.iloc[te].reset_index(drop=True)
    assert not set(tr_raw["artist_key"]) & set(te_raw["artist_key"]), "Sanatçı sızıntısı var!"

    # home_levels ve priors YALNIZCA eğitim setinden hesaplanır
    home_levels = compute_home_levels(tr_raw)
    tr_priors = tr_raw["label"].value_counts(normalize=True).to_dict()
    tr_df = add_features(tr_raw, home_levels)
    te_df = add_features(te_raw, home_levels)

    new_groups = {
        "sanatci_sayisi": ["n_artists"],
        "cikis_ayi": ["month_sin", "month_cos"],
        "onceki_ortalama_yayilma": ["log_prior_mean_spread"],
        "ev_ulkesi": [home_col(h) for h in home_levels + ["Other"]],
    }
    new_feats = [f for g in new_groups.values() for f in g]
    feature_sets = {
        "1_sadece_ses": AUDIO,
        "2_sanatci_gecmisi": HISTORY,
        "3_ses_gecmis": AUDIO + HISTORY,
        "4_yayin_oncesi_tam": AUDIO + HISTORY + new_feats,
        "5_erken_uyari": AUDIO + HISTORY + new_feats + ["day1_countries"],
    }

    print(f"Eğitim: {len(tr_df):,} | Test: {len(te_df):,} (ortak sanatçı yok)")
    base = DummyClassifier(strategy="most_frequent").fit(tr_df[AUDIO], tr_df["label"])
    baseline = scores(te_df["label"], base.predict(te_df[AUDIO]))

    # --- 2a) Özellik seti seçimi (yalnızca eğitim seti CV) ---
    cv = GroupKFold(n_splits=3 if a.quick else 5)
    ytr, gtr = tr_df["label"], tr_df["artist_key"]
    set_cv = {}
    for fs_name in CANDIDATE_SETS:
        fs = feature_sets[fs_name]
        res = cross_validate(get_models(a.n_jobs, fs)["RandomForest"], tr_df[fs], ytr,
                             groups=gtr, cv=cv, scoring="f1_macro", n_jobs=1)["test_score"]
        set_cv[fs_name] = {"f1_macro": round(float(res.mean()), 4), "std": round(float(res.std()), 4)}
    deploy_set = max(set_cv, key=lambda k: set_cv[k]["f1_macro"])
    feats = feature_sets[deploy_set]
    Xtr = tr_df[feats]

    # --- 2b) Model karşılaştırma ---
    sc = {
        "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro",
        "precision_macro": "precision_macro", "recall_macro": "recall_macro",
    }
    rows = []
    for name, model in get_models(a.n_jobs, feats).items():
        t0 = time.time()
        res = cross_validate(model, Xtr, ytr, groups=gtr, cv=cv, scoring=sc, n_jobs=1)
        rows.append({
            "model": name, **{k: round(float(res[f"test_{k}"].mean()), 4) for k in sc},
            "f1_macro_std": round(float(res["test_f1_macro"].std()), 4),
            "sure_sn": round(time.time() - t0, 1),
        })
    pd.DataFrame(rows).sort_values("f1_macro", ascending=False).to_csv(
        r / "results" / "spread_model_comparison.csv", index=False
    )

    # --- 3) Hiperparametre ayarı ---
    spaces = {
        "RandomForest": {
            "n_estimators": [200, 300], "max_depth": [None, 12, 20],
            "min_samples_leaf": [5, 10, 20], "max_features": ["sqrt", 0.5, 0.8],
        },
        "HistGradientBoosting": {
            "learning_rate": [0.03, 0.05, 0.1], "max_iter": [200, 400, 600],
            "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 50, 100],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
    }
    tuned = {}
    for name, space in spaces.items():
        search = RandomizedSearchCV(
            get_models(a.n_jobs, feats)[name], space, n_iter=3 if a.quick else a.n_iter,
            scoring="f1_macro", cv=GroupKFold(n_splits=3), random_state=SEED, n_jobs=1, refit=True,
        )
        search.fit(Xtr, ytr, groups=gtr)
        tuned[name] = (search.best_estimator_, search.best_score_, search.best_params_)
    best_name = max(tuned, key=lambda k: tuned[k][1])
    best_model, best_cv, best_params = tuned[best_name]
    make = lambda f=feats: get_models(a.n_jobs, f)[best_name].set_params(**best_params)  # noqa: E731

    # --- 4) Test seti + Ablation ---
    pred = best_model.predict(te_df[feats])
    test = scores(te_df["label"], pred)
    per_class = pd.DataFrame(
        classification_report(te_df["label"], pred, labels=LABELS, output_dict=True, zero_division=0)
    ).T.loc[LABELS].round(4)

    ab_rows = []
    for fs_name, fs in feature_sets.items():
        m = make(fs).fit(tr_df[fs], tr_df["label"])
        ab_rows.append({"ozellik_seti": fs_name, "model": best_name, **scores(te_df["label"], m.predict(te_df[fs]))})
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(r / "results" / "spread_ablation.csv", index=False)

    plot_ablation(ab, baseline["f1_macro"], deploy_set, r / "results" / "spread_ablation.png")

    # Her yeni bilgi tek başına "ses + geçmiş" modeline ne katıyor?
    base_f1 = float(ab.set_index("ozellik_seti").loc["3_ses_gecmis", "f1_macro"])
    gain_rows = [{"eklenen": "(yok: ses + gecmis)", "f1_macro": base_f1, "fark": 0.0}]
    for g_name, g_feats in new_groups.items():
        fs = AUDIO + HISTORY + g_feats
        f1 = scores(te_df["label"], make(fs).fit(tr_df[fs], tr_df["label"]).predict(te_df[fs]))["f1_macro"]
        gain_rows.append({"eklenen": g_name, "f1_macro": f1, "fark": round(f1 - base_f1, 4)})
    pd.DataFrame(gain_rows).to_csv(r / "results" / "spread_feature_gain.csv", index=False)

    # --- 5) Kalibrasyon (eğitim setinden ayrı sanatçı grubuyla) ---
    f_i, c_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                    .split(tr_df, tr_df["label"], tr_df["artist_key"]))
    fit_df, cal_df = tr_df.iloc[f_i], tr_df.iloc[c_i]
    raw = make(feats).fit(fit_df[feats], fit_df["label"])
    classes = list(raw.classes_)
    p_raw = raw.predict_proba(te_df[feats])
    calib = {}
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(raw, method=method, cv="prefit").fit(cal_df[feats], cal_df["label"])
        calib[method] = (cal, cal.predict_proba(te_df[feats]))
    chosen = "sigmoid"
    cal_model, p_cal = calib[chosen]
    pred_cal = balanced_decision(p_cal, classes, tr_priors)
    deployed = scores(te_df["label"], pred_cal)
    calibration = {
        "method": chosen, "n_fit": int(len(fit_df)), "n_calibration": int(len(cal_df)),
        "uncalibrated": {**prob_scores(te_df["label"], p_raw, classes),
                         **scores(te_df["label"], np.asarray(classes)[p_raw.argmax(axis=1)])},
        **{f"calibrated_{m}": {**prob_scores(te_df["label"], p, classes),
                               **scores(te_df["label"], balanced_decision(p, classes, tr_priors))}
           for m, (_, p) in calib.items()},
        "calibrated_sigmoid_plain_argmax": scores(te_df["label"], np.asarray(classes)[p_cal.argmax(axis=1)]),
    }

    plot_confusion(te_df["label"], pred_cal, "Ülke Yayılımı – Kalibre Model (Test)",
                   r / "results" / "spread_confusion_matrix.png")

    plot_calibration(te_df["label"].to_numpy(), p_raw, p_cal, classes, r / "results" / "spread_calibration.png")

    # Güven-kapsam grafiği (hem Doğruluk hem Macro F1)
    yt = te_df["label"].to_numpy()
    conf = p_cal.max(axis=1)
    cov_rows = []
    for t in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = conf >= t
        if m.sum() == 0:
            continue
        cov_rows.append({
            "esik": t, "kapsam": round(float(m.mean()), 4),
            "dogruluk": round(float((pred_cal[m] == yt[m]).mean()), 4),
            "f1_macro": round(float(f1_score(yt[m], pred_cal[m], average="macro")), 4),
        })
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(r / "results" / "spread_confidence_coverage.csv", index=False)
    plot_coverage(cov_df, r / "results" / "spread_confidence_coverage.png")

    # Karşı-olgusal "aynı şarkı, farklı sanatçı" grafiği: TEST SETİNİ HİÇ GÖRMEMİŞ cal_model ile!
    hist = pd.read_csv(d / "artist_history.csv", keep_default_na=False)
    profiles = artist_profiles(hist, home_levels)
    curve = []
    probe = te_raw.copy()
    for _, pr in profiles.iterrows():
        for col in ["prior_countries", "prior_songs", "prior_mean_spread", "prior_home"]:
            probe[col] = pr[col]
        p = cal_model.predict_proba(add_features(probe, home_levels)[feats])
        curve.append({"profile": pr["profile"], **{c: round(float(p[:, i].mean()), 4)
                                                   for i, c in enumerate(cal_model.classes_)}})

    plot_artist_effect(curve, r / "results" / "spread_artist_effect.png")

    # --- 5b) Zamansal test: 2018-2019 ile eğit, 2020'de test et (home_levels yalnızca geçmişten) ---
    past_raw, fut_raw = raw_df[raw_df["year"] <= 2019], raw_df[raw_df["year"] == 2020]
    t_levels = compute_home_levels(past_raw)
    past, fut = add_features(past_raw, t_levels), add_features(fut_raw, t_levels)
    t_home = [home_col(h) for h in t_levels + ["Other"]]
    t_sets = {
        "1_sadece_ses": AUDIO, "3_ses_gecmis": AUDIO + HISTORY,
        "4_yayin_oncesi_tam": AUDIO + HISTORY + ["n_artists", "month_sin", "month_cos", "log_prior_mean_spread"] + t_home,
    }
    temporal = {k: scores(fut["label"], make(fs).fit(past[fs], past["label"]).predict(fut[fs]))
                for k, fs in t_sets.items()}
    temporal["n_train"], temporal["n_test"] = int(len(past)), int(len(fut))

    # --- 5c) Özellik önemi (permütasyon, test seti) ---
    if deploy_set == "4_yayin_oncesi_tam":
        pi = permutation_importance(best_model, te_df[feats], te_df["label"], scoring="f1_macro",
                                    n_repeats=5, random_state=SEED, n_jobs=1)
        plot_importance(pd.Series(pi.importances_mean, index=feats), new_feats, new_groups["ev_ulkesi"],
                        r / "results" / "spread_feature_importance.png")

    # --- 6) Son dağıtım modeli: tüm veri, sanatçıya göre %85 eğitim / %15 kalibrasyon ---
    final_home_levels = compute_home_levels(raw_df)
    final_priors = raw_df["label"].value_counts(normalize=True).to_dict()
    full_df = add_features(raw_df, final_home_levels)
    final_new_feats = (
        ["n_artists", "month_sin", "month_cos", "log_prior_mean_spread"]
        + [home_col(h) for h in final_home_levels + ["Other"]]
    )
    final_feats = AUDIO + HISTORY + final_new_feats
    f_i, c_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                    .split(full_df, full_df["label"], full_df["artist_key"]))
    final_raw = make(final_feats).fit(full_df.iloc[f_i][final_feats], full_df.iloc[f_i]["label"])
    final = CalibratedClassifierCV(final_raw, method=chosen, cv="prefit").fit(
        full_df.iloc[c_i][final_feats], full_df.iloc[c_i]["label"]
    )

    out = r / "models" / "spread_model.joblib"
    joblib.dump({
        "model": final, "features": final_feats, "classes": list(final.classes_),
        "priors": final_priors, "home_levels": final_home_levels,
        "profiles": artist_profiles(hist, final_home_levels).to_dict(orient="records"),
        "decision": "argmax(calibrated_probability / class_share)",
        "label_bins": {"Tek ulke": "1", "Birkac ulke": "2-5", "Yaygin": "6+"},
    }, out, compress=3)
    shutil.copy(d / "artist_history.csv", r / "models" / "spread_artist_history.csv")
    if (d / "song_library.csv.gz").exists():
        shutil.copy(d / "song_library.csv.gz", r / "models" / "song_library.csv.gz")

    metrics = {
        "model": best_name, "feature_set": deploy_set, "feature_set_cv": set_cv,
        "features": feats, "home_levels": home_levels,
        "best_params": {k: (v if v is None or isinstance(v, (int, float, str)) else str(v)) for k, v in best_params.items()},
        "cv_f1_macro": round(float(best_cv), 4), "test": deployed, "test_uncalibrated": test,
        "baseline_majority": baseline, "per_class_uncalibrated": per_class.to_dict(orient="index"),
        "feature_gain": gain_rows, "calibration": calibration, "confidence_coverage": cov_rows,
        "temporal": temporal, "artist_effect": curve,
        "n_train": int(len(tr_df)), "n_test": int(len(te_df)),
        "class_share": {k: round(float(v), 4) for k, v in final_priors.items()},
    }
    cov_file = d / "spread_coverage.json"
    if cov_file.exists():
        metrics["coverage"] = json.loads(cov_file.read_text(encoding="utf-8"))
    (r / "results" / "spread_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {out} ({out.stat().st_size / 1e6:.1f} MB) | Test Macro F1: {deployed['f1_macro']}")


if __name__ == "__main__":
    main()
