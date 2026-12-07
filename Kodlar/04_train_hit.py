"""
04_train_hit.py
"Hit potansiyeli" modeli (ikili siniflandirma).

- Girdi  : hit_data.parquet (01_prepare_data.py ciktisi, Zenodo verisi)
- Hedef  : is_hit = ayni cikis yilindaki sarkilarin ust %25'i (popularity > 0)
- Ablation (ozellik gruplari):
    1) sadece_ses            : ses ozellikleri
    2) ses_meta              : + cikis yili, explicit, album parca sayisi
    3) ses_meta_takipci      : + log(sanatci takipci sayisi)
    4) ses_meta_sanatci_tam  : + sanatci popularity + sanatci tur sayisi
- Bolme  : sanatci vekiline gore (artist_followers + artist_popularity cifti)
           + ek olarak ZAMAN testi (egitim <= 2021, test >= 2022)
- Model  : Logistic Regression (baseline) ve HistGradientBoosting
- Esik   : validasyon setinde F1'i maksimize eden esik

Calistirma:   python 04_train_hit.py
Hizli deneme: python 04_train_hit.py --quick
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
         "acousticness", "instrumentalness", "liveness", "valence", "tempo", "time_signature"]
META = ["release_year", "explicit", "album_total_tracks"]
FEATURE_SETS = {
    "1_sadece_ses": AUDIO,
    "2_ses_meta": AUDIO + META,
    "3_ses_meta_takipci": AUDIO + META + ["log_followers"],
    "4_ses_meta_sanatci_tam": AUDIO + META + ["log_followers", "artist_popularity", "n_artist_genres"],
}


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def evaluate(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"roc_auc": round(roc_auc_score(y, p), 4),
            "pr_auc": round(average_precision_score(y, p), 4),
            "accuracy": round(accuracy_score(y, pred), 4),
            "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "specificity": round(tn / (tn + fp), 4),
            "f1": round(f1_score(y, pred), 4), "threshold": round(thr, 4)}


def make_hgb(**kw):
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED,
                                          early_stopping=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-iter", type=int, default=8)
    a = ap.parse_args()
    d = Path(a.data_dir)
    (d / "models").mkdir(exist_ok=True)
    (d / "results").mkdir(exist_ok=True)

    df = pd.read_parquet(d / "hit_data.parquet")
    if a.quick:
        df = df.sample(min(len(df), 1500), random_state=SEED)
    df = df.reset_index(drop=True)
    df["explicit"] = df["explicit"].astype(int)
    # Sanatci kimligi yok: ayni sanatcinin sarkilari ayni (takipci, popularity) ciftini paylasir
    groups = (df["artist_followers"].astype(int).astype(str) + "_" + df["artist_popularity"].astype(int).astype(str))
    y = df["is_hit"]
    print(f"Veri: {len(df):,} sarki | ~{groups.nunique():,} sanatci (vekil) | hit orani {y.mean():.3f}")

    # --- Sanatci vekiline gore egitim/test, sonra egitimden validasyon ---
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, y, groups))
    tr_df, te_df = df.iloc[tr], df.iloc[te]
    sub_tr, sub_va = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                          .split(tr_df, tr_df["is_hit"], groups.iloc[tr]))
    fit_df, val_df = tr_df.iloc[sub_tr], tr_df.iloc[sub_va]
    print(f"Egitim {len(fit_df):,} | Validasyon {len(val_df):,} | Test {len(te_df):,}")

    # --- Hiperparametre ayari (tam ozellik seti, kucuk ornek uzerinde) ---
    full = FEATURE_SETS["4_ses_meta_sanatci_tam"]
    tune_df = fit_df.sample(min(len(fit_df), 150_000), random_state=SEED)
    space = {"learning_rate": [0.03, 0.05, 0.1], "max_iter": [200, 400],
             "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 50, 100],
             "l2_regularization": [0.0, 0.1, 1.0]}
    search = RandomizedSearchCV(make_hgb(), space, n_iter=2 if a.quick else a.n_iter,
                                scoring="average_precision", cv=GroupKFold(n_splits=3),
                                random_state=SEED, n_jobs=1)
    t0 = time.time()
    search.fit(tune_df[full], tune_df["is_hit"], groups=groups.loc[tune_df.index])
    best_params = search.best_params_
    print(f"HGB arama: PR-AUC(CV)={search.best_score_:.4f} ({time.time()-t0:.0f} sn) {best_params}")

    # --- Ablation: her ozellik seti icin LR ve HGB ---
    rows, models = [], {}
    for fs_name, feats in FEATURE_SETS.items():
        for mname in ["LogisticRegression", "HistGradientBoosting"]:
            model = (Pipeline([("s", StandardScaler()),
                               ("c", LogisticRegression(max_iter=1000, class_weight="balanced"))])
                     if mname == "LogisticRegression" else make_hgb(**best_params))
            model.fit(fit_df[feats], fit_df["is_hit"])
            thr = best_threshold(val_df["is_hit"], model.predict_proba(val_df[feats])[:, 1])
            res = evaluate(te_df["is_hit"], model.predict_proba(te_df[feats])[:, 1], thr)
            rows.append({"ozellik_seti": fs_name, "model": mname, **res})
            models[(fs_name, mname)] = (model, feats, thr)
            print(f"  {fs_name:24s} {mname:21s} PR-AUC={res['pr_auc']:.3f} ROC-AUC={res['roc_auc']:.3f} F1={res['f1']:.3f}")
    ab = pd.DataFrame(rows)
    ab.to_csv(d / "results" / "hit_ablation.csv", index=False)
    print("\nABLATION (sanatci-bazli test):\n", ab.to_string(index=False))
    print(f"\nRastgele tahmin PR-AUC referansi (hit orani): {te_df['is_hit'].mean():.3f}")

    # --- Ablation grafigi ---
    pivot = ab.pivot(index="ozellik_seti", columns="model", values="pr_auc")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot.barh(ax=ax)
    ax.axvline(te_df["is_hit"].mean(), color="gray", ls="--", label="rastgele")
    ax.set_xlabel("PR-AUC (test)"); ax.set_title("Hangi bilgi hit tahminine katki saglar?")
    ax.legend(); fig.tight_layout(); fig.savefig(d / "results" / "hit_ablation.png", dpi=150)

    # --- Zaman testi: gecmisle egit, gelecekte test et (en iyi HGB seti: "sadece ses" ve "tam") ---
    past = df[df["release_year"] <= 2021]; fut = df[df["release_year"] >= 2022]
    temporal = {}
    if len(fut) > 50 and len(past) > 50:
        for fs_name in ["1_sadece_ses", "4_ses_meta_sanatci_tam"]:
            feats = FEATURE_SETS[fs_name]
            # Zaman testinde yil ozelligi anlamsiz (test yillari egitimde yok): cikar
            feats = [f for f in feats if f != "release_year"]
            m = make_hgb(**best_params).fit(past[feats], past["is_hit"])
            # class_weight="balanced" ile egitildigi icin esik 0.5 (egitim verisinde
            # esik secmek asiri uyum yuzunden yanilticidir)
            temporal[fs_name] = evaluate(fut["is_hit"], m.predict_proba(fut[feats])[:, 1], 0.5)
            print(f"ZAMAN TESTI {fs_name}: {temporal[fs_name]}")

    # --- Tam ozellik seti + HGB modelini (esigiyle birlikte) kaydet ---
    model, feats, thr = models[("4_ses_meta_sanatci_tam", "HistGradientBoosting")]
    joblib.dump({"model": model, "features": feats, "threshold": thr},
                d / "models" / "hit_model.joblib", compress=3)
    (d / "results" / "hit_metrics.json").write_text(json.dumps(
        {"best_params": {k: (v if isinstance(v, (int, float)) else str(v)) for k, v in best_params.items()},
         "ablation": rows, "temporal": temporal, "hit_rate_test": float(te_df["is_hit"].mean())},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nKaydedildi: models/hit_model.joblib, results/hit_metrics.json, hit_ablation.csv/png")


if __name__ == "__main__":
    main()
