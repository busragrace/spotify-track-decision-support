"""
04_train_hit.py
"Hit potansiyeli" modeli (ikili sınıflandırma).

- Girdi  : hit_data.parquet (01_prepare_data.py çıktısı, Zenodo verisi)
- Hedef  : is_hit = aynı çıkış yılındaki şarkıların popülerlikte üst %25'i (popularity > 0)
- Ablation (özellik grupları):
    1) sadece_ses            : ses özellikleri
    2) ses_meta              : + çıkış yılı, explicit, albüm parça sayısı
    3) ses_meta_takipci      : + log(sanatçı takipçi sayısı)
    4) ses_meta_sanatci_tam  : + sanatçı popülerliği + sanatçı tür sayısı
- Kodlama: nominal özellikler (key, time_signature) LogisticRegression için OneHotEncoder,
           HistGradientBoosting için native categorical_features olarak işlenir.
- Bölme  : sanatçı vekiline göre (artist_followers + artist_popularity çifti)
           + ek olarak ZAMAN testi (eğitim <= 2021, test >= 2022)
- Model  : Logistic Regression (baseline), Random Forest (kompakt), HistGradientBoosting
- Eşik   : validasyon setinde F1'i maksimize eden eşik

Çalıştırma:
  python Kodlar/04_train_hit.py --data-dir C:\\Makine_Ogrenmesi
Hızlı deneme:
  python Kodlar/04_train_hit.py --quick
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
AUDIO = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature",
]
CAT_COLS = ["key", "time_signature"]
META = ["release_year", "explicit", "album_total_tracks"]
FEATURE_SETS = {
    "1_sadece_ses": AUDIO,
    "2_ses_meta": AUDIO + META,
    "3_ses_meta_takipci": AUDIO + META + ["log_followers"],
    "4_ses_meta_sanatci_tam": AUDIO + META + ["log_followers", "artist_popularity", "n_artist_genres"],
}
FS_TR = {
    "1_sadece_ses": "1. Sadece ses",
    "2_ses_meta": "2. + Yıl, explicit, albüm",
    "3_ses_meta_takipci": "3. + Sanatçı takipçisi",
    "4_ses_meta_sanatci_tam": "4. + Sanatçı pop. & tür sayısı",
}


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "threshold": round(float(thr), 4),
    }


def make_lr(feats):
    cat = [c for c in CAT_COLS if c in feats]
    num = [c for c in feats if c not in cat]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def make_rf(n_jobs=-1):
    return RandomForestClassifier(
        n_estimators=150, max_depth=16, min_samples_leaf=50, max_features="sqrt",
        class_weight="balanced", n_jobs=n_jobs, random_state=SEED,
    )


def make_hgb(feats=None, **kw):
    cat = [c for c in CAT_COLS if feats is None or c in feats]
    return HistGradientBoostingClassifier(
        class_weight="balanced", categorical_features=cat,
        random_state=SEED, early_stopping=True, **kw,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    d, r = Path(a.data_dir), Path(a.repo_dir)
    (r / "models").mkdir(exist_ok=True)
    (r / "results").mkdir(exist_ok=True)

    df = pd.read_parquet(d / "hit_data.parquet")
    if a.quick:
        df = df.sample(min(len(df), 3000), random_state=SEED)
    df = df.reset_index(drop=True)
    df["explicit"] = df["explicit"].astype(int)
    groups = (df["artist_followers"].astype(int).astype(str) + "_" + df["artist_popularity"].astype(int).astype(str))
    y = df["is_hit"]
    print(f"Veri: {len(df):,} şarkı | ~{groups.nunique():,} sanatçı (vekil) | hit oranı {y.mean():.3f}")

    # --- Sanatçı vekiline göre eğitim/test, sonra eğitimden validasyon ---
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, y, groups))
    tr_df, te_df = df.iloc[tr], df.iloc[te]
    sub_tr, sub_va = next(
        GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
        .split(tr_df, tr_df["is_hit"], groups.iloc[tr])
    )
    fit_df, val_df = tr_df.iloc[sub_tr], tr_df.iloc[sub_va]
    print(f"Eğitim {len(fit_df):,} | Validasyon {len(val_df):,} | Test {len(te_df):,}")

    # --- 1) 3 Model Ailesi CV Karşılaştırması (tam özellik seti, 150k örnek üzerinde) ---
    full = FEATURE_SETS["4_ses_meta_sanatci_tam"]
    tune_df = fit_df.sample(min(len(fit_df), 150_000), random_state=SEED)
    cv_groups = groups.loc[tune_df.index]
    cv = GroupKFold(n_splits=3)
    scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "accuracy": "accuracy", "f1": "f1"}
    cmp_rows = []
    for mname, model in [
        ("LogisticRegression", make_lr(full)),
        ("RandomForest", make_rf(a.n_jobs)),
        ("HistGradientBoosting", make_hgb(full)),
    ]:
        t0 = time.time()
        res = cross_validate(model, tune_df[full], tune_df["is_hit"], groups=cv_groups,
                             cv=cv, scoring=scoring, n_jobs=1)
        cmp_rows.append({
            "model": mname,
            **{k: round(float(res[f"test_{k}"].mean()), 4) for k in scoring},
            "pr_auc_std": round(float(res["test_pr_auc"].std()), 4),
            "sure_sn": round(time.time() - t0, 1),
        })
        print(f"  CV {mname:22s} PR-AUC={cmp_rows[-1]['pr_auc']:.4f} ROC-AUC={cmp_rows[-1]['roc_auc']:.4f} ({cmp_rows[-1]['sure_sn']} sn)")
    cmp_df = pd.DataFrame(cmp_rows).sort_values("pr_auc", ascending=False)
    cmp_df.to_csv(r / "results" / "hit_model_comparison.csv", index=False)

    # --- 2) Hiperparametre ayarı (HGB) ---
    space = {
        "learning_rate": [0.03, 0.05, 0.1],
        "max_iter": [200, 400],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0],
    }
    search = RandomizedSearchCV(
        make_hgb(full), space, n_iter=2 if a.quick else a.n_iter,
        scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1,
    )
    t0 = time.time()
    search.fit(tune_df[full], tune_df["is_hit"], groups=cv_groups)
    best_params = search.best_params_
    print(f"HGB arama: PR-AUC(CV)={search.best_score_:.4f} ({time.time()-t0:.0f} sn) {best_params}")

    # --- 3) Ablation: her özellik seti için LR, RF ve HGB ---
    rows, models = [], {}
    for fs_name, feats in FEATURE_SETS.items():
        for mname in ["LogisticRegression", "RandomForest", "HistGradientBoosting"]:
            if mname == "LogisticRegression":
                model = make_lr(feats)
            elif mname == "RandomForest":
                model = make_rf(a.n_jobs)
            else:
                model = make_hgb(feats, **best_params)
            model.fit(fit_df[feats], fit_df["is_hit"])
            thr = best_threshold(val_df["is_hit"], model.predict_proba(val_df[feats])[:, 1])
            res = evaluate(te_df["is_hit"], model.predict_proba(te_df[feats])[:, 1], thr)
            rows.append({"ozellik_seti": fs_name, "model": mname, **res})
            models[(fs_name, mname)] = (model, feats, thr)
            print(f"  {fs_name:24s} {mname:21s} PR-AUC={res['pr_auc']:.3f} ROC-AUC={res['roc_auc']:.3f} F1={res['f1']:.3f}")
    ab = pd.DataFrame(rows)
    ab.to_csv(r / "results" / "hit_ablation.csv", index=False)
    print(f"\nRastgele tahmin PR-AUC referansı (hit oranı): {te_df['is_hit'].mean():.3f}")

    # --- 4) Ablation grafiği (Türkçe, 3 model) ---
    pivot = ab.pivot(index="ozellik_seti", columns="model", values="pr_auc")
    pivot = pivot[["LogisticRegression", "RandomForest", "HistGradientBoosting"]]
    pivot.index = [FS_TR[k] for k in pivot.index]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    pivot.plot.barh(ax=ax, color=["#9ecae1", "#41ab5d", "#2171b5"])
    ax.axvline(te_df["is_hit"].mean(), color="#cb181d", ls="--", lw=1.3,
               label=f"Rastgele tahmin ({te_df['is_hit'].mean():.3f})")
    ax.set_xlabel("PR-AUC (Test – Görülmemiş Sanatçılar)")
    ax.set_ylabel("")
    ax.set_xlim(0, 0.78)
    ax.set_title("Hangi Bilgi Hit Tahminine Katkı Sağlıyor? (3 Model Karşılaştırması)", fontsize=11, fontweight="bold")
    ax.invert_yaxis()
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(r / "results" / "hit_ablation.png", dpi=150)
    plt.close(fig)

    # --- 5) Zaman testi: geçmişle eğit, gelecekte test et ---
    past = df[df["release_year"] <= 2021]
    fut = df[df["release_year"] >= 2022]
    temporal = {}
    if len(fut) > 50 and len(past) > 50:
        for fs_name in ["1_sadece_ses", "4_ses_meta_sanatci_tam"]:
            feats = [f for f in FEATURE_SETS[fs_name] if f != "release_year"]
            m = make_hgb(feats, **best_params).fit(past[feats], past["is_hit"])
            temporal[fs_name] = evaluate(fut["is_hit"], m.predict_proba(fut[feats])[:, 1], 0.5)
            print(f"ZAMAN TESTİ {fs_name}: {temporal[fs_name]}")

    # --- 6) Tam özellik seti + HGB modelini kaydet ---
    model, feats, thr = models[("4_ses_meta_sanatci_tam", "HistGradientBoosting")]
    joblib.dump({"model": model, "features": feats, "threshold": thr},
                r / "models" / "hit_model.joblib", compress=3)
    (r / "results" / "hit_metrics.json").write_text(json.dumps(
        {
            "best_params": {k: (v if isinstance(v, (int, float)) else str(v)) for k, v in best_params.items()},
            "model_comparison_cv": cmp_rows,
            "ablation": rows,
            "temporal": temporal,
            "hit_rate_test": round(float(te_df["is_hit"].mean()), 4),
            "n_train": int(len(fit_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(te_df)),
        },
        indent=2, ensure_ascii=False,
    ), encoding="utf-8")
    print("\nKaydedildi: models/hit_model.joblib, results/hit_metrics.json, hit_model_comparison.csv, hit_ablation.csv/png")


if __name__ == "__main__":
    main()
