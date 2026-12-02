"""
02_train_playlist.py
Playlist kategorisi (cok sinifli siniflandirma) modeli.

- Girdi : playlist_data.parquet (01_prepare_data.py ciktisi)
- Ozellik: yalnizca ses ozellikleri (+ explicit, log sure). popularity KULLANILMAZ:
           yeni yuklenen bir sarkida henuz yoktur.
- Bolme : sanatciya gore (GroupShuffleSplit + GroupKFold) -> sizinti yok
- Model : Logistic Regression (baseline), Random Forest, HistGradientBoosting
- Cikti : models/playlist_model.joblib, results/*.csv|json|png

Calistirma:   python 02_train_playlist.py
Hizli deneme: python 02_train_playlist.py --quick

Aramayi tekrarlamadan, daha once bulunan parametrelerle calistirmak icin:
  python 02_train_playlist.py --reuse --model HistGradientBoosting
  python 02_train_playlist.py --reuse --model RandomForestCompact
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     RandomizedSearchCV, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence", "tempo",
            "time_signature", "explicit", "log_duration"]


# Daha once RandomizedSearchCV ile bulunan parametreler (--reuse ile kullanilir).
# RandomForest (min_samples_leaf=4, sinirsiz derinlik) diske ~0.5 GB yer kaplar,
# bu yuzden dagitim icin HistGradientBoosting veya kompakt RF onerilir.
PRESETS = {
    "RandomForest": ("RandomForest", 0.4607, {
        "n_estimators": 300, "min_samples_leaf": 4, "max_features": 0.5, "max_depth": None}),
    "HistGradientBoosting": ("HistGradientBoosting", 0.4512, {
        "min_samples_leaf": 20, "max_leaf_nodes": 63, "max_iter": 600,
        "learning_rate": 0.03, "l2_regularization": 0.1}),
    # Boyut icin sinirlandirilmis RF (CV skoru ayrica olculur, burada None)
    "RandomForestCompact": ("RandomForest", None, {
        "n_estimators": 200, "min_samples_leaf": 16, "max_features": 0.5, "max_depth": 20}),
}


def load(path: Path, quick: bool):
    df = pd.read_parquet(path)
    if quick:
        df = df.sample(min(len(df), 1500), random_state=SEED)
    df["explicit"] = df["explicit"].astype(int)
    df["log_duration"] = np.log1p(df["duration_ms"])
    # Sanatci bos ise sarkinin kendisi bir grup olsun
    groups = df["primary_artist"].where(df["primary_artist"] != "", df["track_id"])
    return df, df[FEATURES], df["category"], groups


def specificity_macro(cm):
    """Sinif basina ozgullugun (TN / (TN+FP)) ortalamasi."""
    out = []
    for i in range(cm.shape[0]):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        out.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return float(np.nanmean(out))


def get_models(n_jobs):
    return {
        "LogisticRegression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=n_jobs, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=SEED),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--quick", action="store_true", help="kucuk ornek + az arama (deneme)")
    ap.add_argument("--n-iter", type=int, default=12, help="hiperparametre arama sayisi")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--reuse", action="store_true",
                    help="CV karsilastirma ve aramayi atla, PRESETS'teki parametreleri kullan")
    ap.add_argument("--model", default="HistGradientBoosting", choices=list(PRESETS),
                    help="--reuse ile hangi model/parametre seti kullanilacak")
    a = ap.parse_args()

    d = Path(a.data_dir)
    (d / "models").mkdir(exist_ok=True)
    (d / "results").mkdir(exist_ok=True)

    df, X, y, groups = load(d / "playlist_data.parquet", a.quick)
    print(f"Veri: {X.shape[0]:,} sarki, {groups.nunique():,} sanatci, {y.nunique()} sinif")

    # --- 1) Sanatciya gore egitim / test ayrimi (test seti son degerlendirmeye kadar kapali) ---
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(X, y, groups))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]
    assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "Sanatci sizintisi var!"
    print(f"Egitim: {len(Xtr):,} | Test: {len(Xte):,} (ortak sanatci yok)")

    if a.reuse:
        base_name, best_cv, best_params = PRESETS[a.model]
        best_name = a.model
        print(f"--reuse: {a.model} parametreleri kullaniliyor, arama atlandi")
        best_model = get_models(a.n_jobs)[base_name].set_params(**best_params)
        if best_cv is None:
            best_cv = float(cross_validate(best_model, Xtr, ytr, groups=gtr, cv=GroupKFold(n_splits=3),
                                           scoring="f1_macro")["test_score"].mean())
        best_model.fit(Xtr, ytr)
    else:
        # --- 2) Model karsilastirma: GroupKFold ile capraz dogrulama (yalniz egitim verisi) ---
        n_splits = 3 if a.quick else 5
        cv = GroupKFold(n_splits=n_splits)
        scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro",
                   "precision_macro": "precision_macro", "recall_macro": "recall_macro"}
        rows = []
        for name, model in get_models(a.n_jobs).items():
            t0 = time.time()
            r = cross_validate(model, Xtr, ytr, groups=gtr, cv=cv, scoring=scoring, n_jobs=1)
            rows.append({"model": name,
                         **{k: round(r[f"test_{k}"].mean(), 4) for k in scoring},
                         "f1_macro_std": round(r["test_f1_macro"].std(), 4),
                         "sure_sn": round(time.time() - t0, 1)})
            print(f"  {name:22s} F1(macro)={rows[-1]['f1_macro']:.4f}  ({rows[-1]['sure_sn']} sn)")
        cmp_df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
        cmp_df.to_csv(d / "results" / "playlist_model_comparison.csv", index=False)
        print("\nCV karsilastirmasi:\n", cmp_df.to_string(index=False))

        # --- 3) Hiperparametre ayari: en iyi iki agac modeli icin RandomizedSearchCV ---
        spaces = {
            "RandomForest": {
                "n_estimators": [200, 300, 500],
                "max_depth": [None, 12, 20, 30],
                "min_samples_leaf": [1, 2, 4, 8],
                "max_features": ["sqrt", 0.5, 0.8]},
            "HistGradientBoosting": {
                "learning_rate": [0.03, 0.05, 0.1, 0.2],
                "max_iter": [200, 400, 600],
                "max_leaf_nodes": [15, 31, 63],
                "min_samples_leaf": [20, 50, 100],
                "l2_regularization": [0.0, 0.1, 1.0]},
        }
        tuned = {}
        n_iter = 3 if a.quick else a.n_iter
        for name, space in spaces.items():
            t0 = time.time()
            search = RandomizedSearchCV(
                get_models(a.n_jobs)[name], space, n_iter=n_iter, scoring="f1_macro",
                cv=GroupKFold(n_splits=3), random_state=SEED, n_jobs=1, refit=True)
            search.fit(Xtr, ytr, groups=gtr)
            tuned[name] = (search.best_estimator_, search.best_score_, search.best_params_)
            print(f"\n{name}: en iyi CV F1(macro)={search.best_score_:.4f} ({time.time()-t0:.0f} sn)")
            print("  params:", search.best_params_)

        best_name = max(tuned, key=lambda k: tuned[k][1])
        best_model, best_cv, best_params = tuned[best_name]
        print(f"\nSecilen model: {best_name}")


    # --- 4) Test seti: son degerlendirme (tek sefer) ---
    pred = best_model.predict(Xte)
    labels = sorted(y.unique())
    cm = confusion_matrix(yte, pred, labels=labels)
    metrics = {
        "model": best_name, "best_params": {k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                                            for k, v in best_params.items()},
        "cv_f1_macro": round(best_cv, 4),
        "test_accuracy": round(accuracy_score(yte, pred), 4),
        "test_precision_macro": round(precision_score(yte, pred, average="macro", zero_division=0), 4),
        "test_recall_macro": round(recall_score(yte, pred, average="macro", zero_division=0), 4),
        "test_specificity_macro": round(specificity_macro(cm), 4),
        "test_f1_macro": round(f1_score(yte, pred, average="macro"), 4),
        "majority_class_baseline_acc": round(float((yte == yte.value_counts().idxmax()).mean()), 4),
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "features": FEATURES,
    }
    print("\nTEST SONUCLARI:\n", json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nSinif bazli rapor:\n", classification_report(yte, pred, zero_division=0))
    (d / "results" / f"playlist_metrics_{best_name}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- 5) Karisiklik matrisi (satir normalize) ---
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
    ax.set_title(f"Karisiklik matrisi (satir normalize) - {best_name}")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(d / "results" / f"playlist_confusion_matrix_{best_name}.png", dpi=150)

    # --- 7) Modeli tum egitim+test verisiyle yeniden egitip kaydet ---
    base = PRESETS[a.model][0] if a.reuse else best_name
    final = get_models(a.n_jobs)[base].set_params(**best_params)
    final.fit(X, y)
    out = d / "models" / f"playlist_model_{best_name}.joblib"
    joblib.dump({"model": final, "features": FEATURES, "classes": list(final.classes_)},
                out, compress=3)
    print(f"\nKaydedildi: {out} ({out.stat().st_size / 1e6:.0f} MB)")


    # --- 6) Ozellik onemi (permutation importance, test seti) ---
    from sklearn.inspection import permutation_importance
    # Paralel calistirmak buyuk modelleri kopyalayip MemoryError verdirebiliyor:
    # n_jobs=1 ve test setinden 3000 satirlik ornek kullan.
    sub = Xte.sample(min(3000, len(Xte)), random_state=SEED)
    pi = permutation_importance(best_model, sub, yte.loc[sub.index], scoring="f1_macro",
                                n_repeats=3, random_state=SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax); ax.set_title("Ozellik onemi (permutation, F1 dususu)")
    fig.tight_layout(); fig.savefig(d / "results" / f"playlist_feature_importance_{best_name}.png", dpi=150)


if __name__ == "__main__":
    main()
