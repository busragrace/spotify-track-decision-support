"""
02_train_playlist.py
Playlist kategorisi (8 sınıflı çok sınıflı sınıflandırma) modeli.

- Girdi  : playlist_data.parquet (01_prepare_data.py çıktısı)
- Özellik: yalnızca ses özellikleri (+ explicit, log süre). popularity KULLANILMAZ
           (yeni yüklenen bir şarkıda henüz yoktur).
- Kodlama: nominal özellikler (key, time_signature) LogisticRegression için OneHotEncoder,
           HistGradientBoosting için native categorical_features olarak işlenir.
- Bölme  : sanatçıya göre (GroupShuffleSplit + GroupKFold) -> sızıntı yok
- Model  : Logistic Regression (baseline), Random Forest, Random Forest (Kompakt),
           HistGradientBoosting (dağıtım modeli)
- Çıktı  : models/playlist_model_HistGradientBoosting.joblib, results/playlist_*.csv|json|png

Çalıştırma:
  python Kodlar/02_train_playlist.py --data-dir C:\\Makine_Ogrenmesi
Hızlı deneme:
  python Kodlar/02_train_playlist.py --quick
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, top_k_accuracy_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
FEATURES = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "time_signature", "explicit", "log_duration",
]
CAT_COLS = ["key", "time_signature"]
NUM_COLS = [c for c in FEATURES if c not in CAT_COLS]

CAT_TR = {
    "Latin/Dunya": "Latin/Dünya",
    "Chill/Enstrumantal": "Chill/Enstrümantal",
}

FEATURE_TR = {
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
    "explicit": "Explicit İçerik",
    "log_duration": "Log(Süre)",
}


def load(path: Path, quick: bool):
    df = pd.read_parquet(path)
    df["category"] = df["category"].replace(CAT_TR)
    df = df[df["duration_ms"] > 0].reset_index(drop=True)
    if quick:
        df = df.sample(min(len(df), 1500), random_state=SEED).reset_index(drop=True)
    df["explicit"] = df["explicit"].astype(int)
    df["log_duration"] = np.log1p(df["duration_ms"])
    groups = df["primary_artist"].where(df["primary_artist"] != "", df["track_id"])
    return df, df[FEATURES], df["category"], groups


def specificity_macro(cm):
    """Sınıf başına özgüllüğün (TN / (TN+FP)) ortalaması."""
    out = []
    for i in range(cm.shape[0]):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        out.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return float(np.nanmean(out))


def make_lr(num_cols=None, cat_cols=None):
    num_cols = num_cols if num_cols is not None else NUM_COLS
    cat_cols = cat_cols if cat_cols is not None else CAT_COLS
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def make_hgb(**kw):
    return HistGradientBoostingClassifier(
        class_weight="balanced",
        categorical_features=CAT_COLS,
        random_state=SEED,
        **kw,
    )


def get_models(n_jobs):
    return {
        "LogisticRegression": make_lr(),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=n_jobs, random_state=SEED
        ),
        "RandomForestCompact": RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_leaf=16, max_features=0.5,
            class_weight="balanced", n_jobs=n_jobs, random_state=SEED
        ),
        "HistGradientBoosting": make_hgb(),
    }


def add_interaction_features(X: pd.DataFrame) -> pd.DataFrame:
    """Alan bilgisine dayalı etkileşim özellikleri (CV deneyi için)."""
    X2 = X.copy()
    X2["energy_x_dance"] = X2["energy"] * X2["danceability"]
    X2["acoustic_minus_energy"] = X2["acousticness"] - X2["energy"]
    X2["loudness_x_energy"] = X2["loudness"] * X2["energy"]
    X2["vocal_ratio"] = X2["speechiness"] / (X2["instrumentalness"] + 0.05)
    return X2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--quick", action="store_true", help="küçük örnek + az arama (deneme)")
    ap.add_argument("--n-iter", type=int, default=12, help="hiperparametre arama sayısı")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--deploy-model", default="HistGradientBoosting",
                    choices=["HistGradientBoosting", "RandomForestCompact"])
    a = ap.parse_args()

    d, r = Path(a.data_dir), Path(a.repo_dir)
    (r / "models").mkdir(exist_ok=True)
    (r / "results").mkdir(exist_ok=True)

    df, X, y, groups = load(d / "playlist_data.parquet", a.quick)
    print(f"Veri: {X.shape[0]:,} şarkı, {groups.nunique():,} sanatçı, {y.nunique()} sınıf")

    # --- 1) Sanatçıya göre eğitim / test ayrımı ---
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(X, y, groups))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]
    assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "Sanatçı sızıntısı var!"
    print(f"Eğitim: {len(Xtr):,} | Test: {len(Xte):,} (ortak sanatçı yok)")

    # --- 2) Model karşılaştırma: GroupKFold çapraz doğrulama ---
    n_splits = 3 if a.quick else 5
    cv = GroupKFold(n_splits=n_splits)
    scoring = {
        "accuracy": "accuracy", "f1_macro": "f1_macro",
        "precision_macro": "precision_macro", "recall_macro": "recall_macro",
    }
    rows = []
    for name, model in get_models(a.n_jobs).items():
        t0 = time.time()
        res = cross_validate(model, Xtr, ytr, groups=gtr, cv=cv, scoring=scoring, n_jobs=1)
        rows.append({
            "model": name,
            **{k: round(float(res[f"test_{k}"].mean()), 4) for k in scoring},
            "f1_macro_std": round(float(res["test_f1_macro"].std()), 4),
            "sure_sn": round(time.time() - t0, 1),
        })
        print(f"  {name:22s} F1(macro)={rows[-1]['f1_macro']:.4f} ± {rows[-1]['f1_macro_std']:.4f} ({rows[-1]['sure_sn']} sn)")
    cmp_df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    cmp_df.to_csv(r / "results" / "playlist_model_comparison.csv", index=False)

    # --- 2b) Özellik mühendisliği (etkileşim) CV kontrolü ---
    Xtr_fe = add_interaction_features(Xtr)
    fe_cv = cross_validate(make_hgb(), Xtr_fe, ytr, groups=gtr, cv=GroupKFold(n_splits=3),
                           scoring="f1_macro", n_jobs=1)["test_score"]
    base_cv3 = cross_validate(make_hgb(), Xtr, ytr, groups=gtr, cv=GroupKFold(n_splits=3),
                              scoring="f1_macro", n_jobs=1)["test_score"]
    fe_check = {
        "base_14_features_cv_f1": round(float(base_cv3.mean()), 4),
        "with_4_interactions_cv_f1": round(float(fe_cv.mean()), 4),
        "delta": round(float(fe_cv.mean() - base_cv3.mean()), 4),
    }
    print("Özellik mühendisliği (CV):", fe_check)

    # --- 3) Hiperparametre ayarı: HistGradientBoosting için RandomizedSearchCV ---
    hgb_space = {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_iter": [300, 500, 600],
        "max_leaf_nodes": [31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0],
    }
    t0 = time.time()
    search = RandomizedSearchCV(
        make_hgb(), hgb_space, n_iter=3 if a.quick else a.n_iter,
        scoring="f1_macro", cv=GroupKFold(n_splits=3), random_state=SEED, n_jobs=1, refit=True,
    )
    search.fit(Xtr, ytr, groups=gtr)
    best_name = "HistGradientBoosting"
    best_model = search.best_estimator_
    best_cv = float(search.best_score_)
    best_params = search.best_params_
    print(f"\n{best_name}: en iyi CV F1(macro)={best_cv:.4f} ({time.time()-t0:.0f} sn)")
    print("  params:", best_params)

    # --- 4) Test seti: son değerlendirme (tek sefer) ---
    pred = best_model.predict(Xte)
    proba_te = best_model.predict_proba(Xte)
    labels = sorted(y.unique())
    cm = confusion_matrix(yte, pred, labels=labels)
    report_dict = classification_report(yte, pred, labels=labels, output_dict=True, zero_division=0)
    per_class = {
        c: {
            "precision": round(float(report_dict[c]["precision"]), 4),
            "recall": round(float(report_dict[c]["recall"]), 4),
            "f1": round(float(report_dict[c]["f1-score"]), 4),
            "support": int(report_dict[c]["support"]),
        }
        for c in labels
    }

    metrics = {
        "model": best_name,
        "best_params": {k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                        for k, v in best_params.items()},
        "cv_f1_macro": round(best_cv, 4),
        "test_accuracy": round(float(accuracy_score(yte, pred)), 4),
        "test_top2_accuracy": round(float(top_k_accuracy_score(yte, proba_te, k=2, labels=best_model.classes_)), 4),
        "test_top3_accuracy": round(float(top_k_accuracy_score(yte, proba_te, k=3, labels=best_model.classes_)), 4),
        "test_precision_macro": round(float(precision_score(yte, pred, average="macro", zero_division=0)), 4),
        "test_recall_macro": round(float(recall_score(yte, pred, average="macro", zero_division=0)), 4),
        "test_specificity_macro": round(specificity_macro(cm), 4),
        "test_f1_macro": round(float(f1_score(yte, pred, average="macro")), 4),
        "majority_class_baseline_acc": round(float((yte == yte.value_counts().idxmax()).mean()), 4),
        "feature_engineering_check": fe_check,
        "per_class": per_class,
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "features": FEATURES,
    }
    print("\nTEST SONUÇLARI:\n", json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nSınıf bazlı rapor:\n", classification_report(yte, pred, labels=labels, zero_division=0))
    (r / "results" / f"playlist_metrics_{best_name}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- 5) Karışıklık matrisi (satır normalize, Türkçe) ---
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=38, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8.5)
    ax.set_xlabel("Tahmin Edilen Kategori", fontsize=10)
    ax.set_ylabel("Gerçek Kategori", fontsize=10)
    ax.set_title(f"Playlist Karışıklık Matrisi (Satır Normalize) – {best_name}", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Satır Oranı")
    fig.tight_layout()
    fig.savefig(r / "results" / f"playlist_confusion_matrix_{best_name}.png", dpi=150)
    plt.close(fig)

    # --- 6) Özellik önemi (permutation importance, test seti) ---
    sub = Xte.sample(min(3000, len(Xte)), random_state=SEED)
    pi = permutation_importance(
        best_model, sub, yte.loc[sub.index], scoring="f1_macro",
        n_repeats=5, random_state=SEED, n_jobs=1,
    )
    imp = pd.Series(pi.importances_mean, index=[FEATURE_TR[f] for f in FEATURES]).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    imp.plot.barh(ax=ax, color="#2b8cbe")
    ax.set_xlabel("Macro F1 Düşüşü (Permütasyon Önemi)")
    ax.set_title(f"Playlist Modeli Özellik Önemi – {best_name}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(r / "results" / f"playlist_feature_importance_{best_name}.png", dpi=150)
    plt.close(fig)

    # --- 7) Modeli tüm veriyle yeniden eğitip kaydet ---
    final = make_hgb(**best_params)
    final.fit(X, y)
    out = r / "models" / f"playlist_model_{best_name}.joblib"
    joblib.dump({"model": final, "features": FEATURES, "classes": list(final.classes_)}, out, compress=3)
    print(f"\nKaydedildi: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
