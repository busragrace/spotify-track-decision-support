"""
06_train_spread.py
"Yayilma" modeli (3 sinifli siniflandirma): sarki tek ulkede mi kalir, birkac ulkeye mi
yayilir, yoksa genis capta mi (6+ ulke) listeye girer?

Hit modelinden farki: etiket Spotify'in popularity skoru degil, gercek liste verisi
(69 bolgenin gunluk Top 200 listesi). Bu yuzden "hit sesten cok sanatciya bagli"
bulgusunu ikinci ve bagimsiz bir kaynakla sinar.

- Girdi : spread_data.parquet (05_prepare_spread.py ciktisi)
- Donem : listeye ilk girisi 2018-2020 olan sarkilar
          (2017: sanatci gecmisi veri baslangicindan once oldugu icin eksik gorunur;
           2021: ses ozelligi eslesmesi %20'ye dusuyor)
- Ablation (ozellik gruplari):
    1) sadece_ses            : ses ozellikleri + explicit + log sure
    2) sanatci_gecmisi       : sanatcinin daha once ulastigi ulke ve sarki sayisi
    3) ses_gecmis            : 1 + 2
    4) yayin_oncesi_tam      : 3 + sanatci sayisi, ay, onceki sarkilarin ortalama yayilmasi,
                               sanatcinin "ev" ulkesi
       Uygulamaya 3 mu 4 mu girecek: test setine bakmadan, egitim verisinde GroupKFold ile secilir.
    5) erken_uyari           : 4 + sarkinin ilk gun kac ulkede listeye girdigi
                               (ilk gun listesi gorulduktan sonra)
  Ayrica her yeni bilginin 3'e tek basina ne kattigi olculur (spread_feature_gain.csv).
- Bolme : sanatciya gore (GroupShuffleSplit + GroupKFold) -> sizinti yok
          + ZAMAN testi (2018-2019 ile egit, 2020'de test et)
- Model : Logistic Regression (baseline), Random Forest, HistGradientBoosting
- Kalibrasyon: class_weight="balanced" skorlari gercek olasilik degildir. Egitim verisinden
          sanatciya gore ayrilan bir kalibrasyon parcasiyla sigmoid kalibrasyon yapilir
          (yontem testten once secildi; isotonic yalnizca karsilastirma icin raporlanir).
          Karar kurali: argmax( kalibre olasilik / sinif orani ). Boylece olasiliklar
          gercekci olur, nadir siniflar da korunur (balanced ile ayni amac).
- Cikti : models/spread_model.joblib, models/spread_artist_history.csv,
          models/song_library.csv.gz, results/spread_*

Calistirma:   python 06_train_spread.py --data-dir C:\\Makine_Ogrenmesi
Hizli deneme: python 06_train_spread.py --quick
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss, precision_score, recall_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
LABELS = ["Tek ulke", "Birkac ulke", "Yaygin"]
AUDIO = ["danceability", "energy", "key", "loudness", "mode", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "time_signature", "explicit", "log_duration"]
HISTORY = ["log_prior_countries", "log_prior_songs"]
NEW_GROUPS = {  # yayin oncesi bilinen ek bilgiler; ev ulkesi sutunlari load() icinde eklenir
    "sanatci_sayisi": ["n_artists"],
    "cikis_ayi": ["release_month"],
    "onceki_ortalama_yayilma": ["log_prior_mean_spread"],
    "ev_ulkesi": None,
}
CANDIDATE_SETS = ["3_ses_gecmis", "4_yayin_oncesi_tam"]  # uygulamaya hangisi girecek: CV ile secilir
MIN_HOME_SONGS = 300  # bu kadar sarkisi olan ulkeler ayri sutun, digerleri "Other"


def specificity_macro(cm):
    """Sinif basina ozgullugun (TN / (TN+FP)) ortalamasi."""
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
        "f1_macro": f1_score(y, pred, average="macro")}.items()}


def prob_scores(y, proba, classes):
    """Olasiliklarin kalitesi: log loss, Brier (sinif ortalamasi), en yuksek olasilik icin ECE."""
    Y = np.stack([(np.asarray(y) == c).astype(float) for c in classes], axis=1)
    brier = float(np.mean(np.sum((proba - Y) ** 2, axis=1)))
    conf = proba.max(axis=1)
    hit = (np.asarray(classes)[proba.argmax(axis=1)] == np.asarray(y)).astype(float)
    bins = np.clip((conf * 10).astype(int), 0, 9)
    ece = float(sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                    for b in range(10) if (bins == b).any()))
    return {"log_loss": round(float(log_loss(y, proba, labels=classes)), 4),
            "brier": round(brier, 4), "ece_top": round(ece, 4)}


def balanced_decision(proba, classes, priors):
    """Kalibre olasiligi sinif oranina bol: nadir sinifin 'beklenenden yuksek' olasiligi one cikar."""
    w = np.array([priors[c] for c in classes])
    return np.asarray(classes)[(proba / w).argmax(axis=1)]


def get_models(n_jobs):
    return {
        "LogisticRegression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=n_jobs, random_state=SEED),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
    }


def add_features(df: pd.DataFrame, home_levels):
    """Ham sutunlardan model ozelliklerini uretir (uygulamadaki predict_spread ile ayni)."""
    df = df.copy()
    df["explicit"] = df["explicit"].astype(int)
    df["log_duration"] = np.log1p(df["duration_ms"])
    df["log_prior_countries"] = np.log1p(df["prior_countries"])
    df["log_prior_songs"] = np.log1p(df["prior_songs"])
    df["log_prior_mean_spread"] = np.log1p(df["prior_mean_spread"])
    home = df["prior_home"].fillna("").where(df["prior_home"].fillna("").isin(home_levels), "Other")
    for h in home_levels + ["Other"]:
        df[home_col(h)] = (home == h).astype(int)
    return df


def home_col(h):
    return "home_" + (h or "none").replace(" ", "_")


def load(path: Path, quick: bool):
    df = pd.read_parquet(path)
    df = df[df["year"].between(2018, 2020)].reset_index(drop=True)
    if quick:
        df = df.sample(min(len(df), 3000), random_state=SEED).reset_index(drop=True)
    counts = df["prior_home"].fillna("").value_counts()
    levels = sorted([h for h, n in counts.items() if n >= MIN_HOME_SONGS and h not in ("", "Global")])
    home_levels = ["", "Global"] + levels
    return add_features(df, home_levels), home_levels


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=LABELS)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek"); ax.set_title(title)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def artist_profiles(hist: pd.DataFrame, home_levels):
    """'Ayni sarki, farkli sanatci' icin gercekci sanatci profilleri (gercek sanatcilarin medyani)."""
    buckets = [("Yeni sanatci", 0, 0), ("1 ulke", 1, 1), ("2-5 ulke", 2, 5), ("6-20 ulke", 6, 20),
               ("21-50 ulke", 21, 50), ("51+ ulke", 51, 999)]
    rows = []
    for name, lo, hi in buckets:
        if hi == 0:
            rows.append({"profile": name, "prior_countries": 0, "prior_songs": 0,
                         "prior_mean_spread": 0.0, "prior_home": ""})
            continue
        g = hist[hist["prior_countries"].between(lo, hi)]
        home = g["prior_home"].mode().iat[0] if len(g) else ""
        rows.append({"profile": name, "prior_countries": int(g["prior_countries"].median()),
                     "prior_songs": int(g["prior_songs"].median()),
                     "prior_mean_spread": float(g["prior_mean_spread"].median()),
                     "prior_home": home if home in home_levels else "Other"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"C:\Makine_Ogrenmesi")
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent),
                    help="models/ ve results/ klasorlerinin yazilacagi yer")
    ap.add_argument("--quick", action="store_true", help="kucuk ornek + az arama (deneme)")
    ap.add_argument("--n-iter", type=int, default=12, help="hiperparametre arama sayisi")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    d, r = Path(a.data_dir), Path(a.repo_dir)
    (r / "models").mkdir(exist_ok=True)
    (r / "results").mkdir(exist_ok=True)

    df, home_levels = load(d / "spread_data.parquet", a.quick)
    NEW_GROUPS["ev_ulkesi"] = [home_col(h) for h in home_levels + ["Other"]]
    new_feats = [f for g in NEW_GROUPS.values() for f in g]
    feature_sets = {
        "1_sadece_ses": AUDIO,
        "2_sanatci_gecmisi": HISTORY,
        "3_ses_gecmis": AUDIO + HISTORY,
        "4_yayin_oncesi_tam": AUDIO + HISTORY + new_feats,
        "5_erken_uyari": AUDIO + HISTORY + new_feats + ["day1_countries"],
    }
    y, groups = df["label"], df["artist_key"]
    priors = y.value_counts(normalize=True).to_dict()
    print(f"Veri: {len(df):,} sarki, {groups.nunique():,} sanatci | sinif oranlari: "
          f"{ {k: round(v, 3) for k, v in priors.items()} } | ev ulkesi seviyeleri: {home_levels}")

    # --- 1) Sanatciya gore egitim / test ayrimi (test seti son degerlendirmeye kadar kapali) ---
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, y, groups))
    tr_df, te_df = df.iloc[tr], df.iloc[te]
    assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "Sanatci sizintisi var!"
    print(f"Egitim: {len(tr_df):,} | Test: {len(te_df):,} (ortak sanatci yok)")
    base = DummyClassifier(strategy="most_frequent").fit(tr_df[AUDIO], tr_df["label"])
    baseline = scores(te_df["label"], base.predict(te_df[AUDIO]))
    print("Cogunluk sinifi baseline:", baseline)

    # --- 2a) Ozellik seti secimi: yeni bilgiler CV'de ise yariyor mu? (test seti kapali) ---
    cv = GroupKFold(n_splits=3 if a.quick else 5)
    ytr, gtr = tr_df["label"], groups.iloc[tr]
    set_cv = {}
    for fs_name in CANDIDATE_SETS:
        res = cross_validate(get_models(a.n_jobs)["RandomForest"], tr_df[feature_sets[fs_name]], ytr,
                             groups=gtr, cv=cv, scoring="f1_macro", n_jobs=1)["test_score"]
        set_cv[fs_name] = {"f1_macro": round(float(res.mean()), 4), "std": round(float(res.std()), 4)}
        print(f"  OZELLIK SETI CV {fs_name:22s} F1(macro)={res.mean():.4f} +- {res.std():.4f}")
    deploy_set = max(set_cv, key=lambda k: set_cv[k]["f1_macro"])
    print(f"Uygulamaya girecek ozellik seti: {deploy_set}")

    # --- 2b) Model karsilastirma: GroupKFold capraz dogrulama (secilen ozellik seti) ---
    feats = feature_sets[deploy_set]
    Xtr = tr_df[feats]
    sc = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro",
          "precision_macro": "precision_macro", "recall_macro": "recall_macro"}
    rows = []
    for name, model in get_models(a.n_jobs).items():
        t0 = time.time()
        res = cross_validate(model, Xtr, ytr, groups=gtr, cv=cv, scoring=sc, n_jobs=1)
        rows.append({"model": name, **{k: round(res[f"test_{k}"].mean(), 4) for k in sc},
                     "f1_macro_std": round(res["test_f1_macro"].std(), 4), "sure_sn": round(time.time() - t0, 1)})
        print(f"  {name:22s} F1(macro)={rows[-1]['f1_macro']:.4f} +- {rows[-1]['f1_macro_std']:.4f}")
    pd.DataFrame(rows).sort_values("f1_macro", ascending=False).to_csv(
        r / "results" / "spread_model_comparison.csv", index=False)

    # --- 3) Hiperparametre ayari: iki agac modeli icin RandomizedSearchCV ---
    spaces = {
        "RandomForest": {"n_estimators": [200, 300], "max_depth": [None, 12, 20],
                         "min_samples_leaf": [5, 10, 20], "max_features": ["sqrt", 0.5, 0.8]},
        "HistGradientBoosting": {"learning_rate": [0.03, 0.05, 0.1], "max_iter": [200, 400, 600],
                                 "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [20, 50, 100],
                                 "l2_regularization": [0.0, 0.1, 1.0]},
    }
    tuned = {}
    for name, space in spaces.items():
        t0 = time.time()
        search = RandomizedSearchCV(get_models(a.n_jobs)[name], space, n_iter=3 if a.quick else a.n_iter,
                                    scoring="f1_macro", cv=GroupKFold(n_splits=3), random_state=SEED,
                                    n_jobs=1, refit=True)
        search.fit(Xtr, ytr, groups=gtr)
        tuned[name] = (search.best_estimator_, search.best_score_, search.best_params_)
        print(f"{name}: en iyi CV F1(macro)={search.best_score_:.4f} ({time.time()-t0:.0f} sn) {search.best_params_}")
    best_name = max(tuned, key=lambda k: tuned[k][1])
    best_model, best_cv, best_params = tuned[best_name]
    make = lambda: get_models(a.n_jobs)[best_name].set_params(**best_params)  # noqa: E731
    print(f"Secilen model: {best_name}")

    # --- 4) Test seti: secilen model, kalibrasyonsuz (tek sefer) ---
    pred = best_model.predict(te_df[feats])
    test = scores(te_df["label"], pred)
    print("TEST (kalibrasyonsuz):", test)
    print(classification_report(te_df["label"], pred, labels=LABELS, digits=3, zero_division=0))
    per_class = pd.DataFrame(classification_report(te_df["label"], pred, labels=LABELS, output_dict=True,
                                                   zero_division=0)).T.loc[LABELS].round(4)

    # --- 5) Ablation: hangi bilgi yayilmayi aciklar? (ayni test seti, ayni model ayari) ---
    ab_rows = []
    for fs_name, fs in feature_sets.items():
        m = make().fit(tr_df[fs], tr_df["label"])
        ab_rows.append({"ozellik_seti": fs_name, "model": best_name, **scores(te_df["label"], m.predict(te_df[fs]))})
        print(f"  ABLATION {fs_name:22s} F1(macro)={ab_rows[-1]['f1_macro']:.4f}")
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(r / "results" / "spread_ablation.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(ab["ozellik_seti"], ab["f1_macro"], color=["#c6dbef", "#9ecae1", "#6baed6", "#2171b5", "#08306b"])
    ax.axvline(baseline["f1_macro"], color="gray", ls="--", label="cogunluk sinifi")
    for i, v in enumerate(ab["f1_macro"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center")
    ax.set_xlabel("Macro F1 (test, gorulmemis sanatcilar)"); ax.set_xlim(0, 1)
    ax.set_title("Hangi bilgi sarkinin kac ulkeye yayilacagini aciklar?")
    ax.invert_yaxis(); ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(r / "results" / "spread_ablation.png", dpi=150); plt.close(fig)

    # Her yeni bilgi tek basina "ses + gecmis" modeline ne katiyor?
    base_f1 = ab.set_index("ozellik_seti").loc["3_ses_gecmis", "f1_macro"]
    gain_rows = [{"eklenen": "(yok: ses + gecmis)", "f1_macro": base_f1, "fark": 0.0}]
    for g_name, g_feats in NEW_GROUPS.items():
        fs = AUDIO + HISTORY + g_feats
        f1 = scores(te_df["label"], make().fit(tr_df[fs], tr_df["label"]).predict(te_df[fs]))["f1_macro"]
        gain_rows.append({"eklenen": g_name, "f1_macro": f1, "fark": round(f1 - base_f1, 4)})
        print(f"  + {g_name:26s} F1(macro)={f1:.4f} ({f1 - base_f1:+.4f})")
    gain = pd.DataFrame(gain_rows)
    gain.to_csv(r / "results" / "spread_feature_gain.csv", index=False)

    # --- 6) Kalibrasyon: egitimden sanatciya gore %20 kalibrasyon parcasi ayir ---
    f_i, c_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                    .split(tr_df, tr_df["label"], groups.iloc[tr]))
    fit_df, cal_df = tr_df.iloc[f_i], tr_df.iloc[c_i]
    raw = make().fit(fit_df[feats], fit_df["label"])
    classes = list(raw.classes_)
    p_raw = raw.predict_proba(te_df[feats])
    calib = {}
    for method in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(raw, method=method, cv="prefit").fit(cal_df[feats], cal_df["label"])
        p = cal.predict_proba(te_df[feats])
        calib[method] = (cal, p)
    chosen = "sigmoid"  # testten once secildi
    cal_model, p_cal = calib[chosen]
    calibration = {
        "method": chosen, "n_fit": int(len(fit_df)), "n_calibration": int(len(cal_df)),
        "uncalibrated": {**prob_scores(te_df["label"], p_raw, classes),
                         **scores(te_df["label"], np.asarray(classes)[p_raw.argmax(axis=1)])},
        "calibrated_sigmoid": {**prob_scores(te_df["label"], calib["sigmoid"][1], classes),
                               **scores(te_df["label"], balanced_decision(calib["sigmoid"][1], classes, priors))},
        "calibrated_isotonic": {**prob_scores(te_df["label"], calib["isotonic"][1], classes),
                                **scores(te_df["label"], balanced_decision(calib["isotonic"][1], classes, priors))},
        "calibrated_sigmoid_plain_argmax": scores(te_df["label"], np.asarray(classes)[p_cal.argmax(axis=1)]),
    }
    for k, v in calibration.items():
        if isinstance(v, dict):
            print(f"  KALIBRASYON {k}: {v}")

    # Guvenilirlik grafigi: model "%x" dediginde gercekte ne kadar oluyor?
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    yt = te_df["label"].to_numpy()
    for ax, c in zip(axes, LABELS):
        i = classes.index(c)
        for p, lab, st in [(p_raw[:, i], "kalibrasyonsuz", "s--"), (p_cal[:, i], "kalibre (sigmoid)", "o-")]:
            q = pd.qcut(p, 10, duplicates="drop")
            g = pd.DataFrame({"p": p, "y": yt == c, "b": q}).groupby("b", observed=True).mean()
            ax.plot(g["p"], g["y"], st, label=lab)
        ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
        ax.set_title(c); ax.set_xlabel("Modelin verdigi olasilik"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Gercekte olma orani"); axes[0].legend()
    fig.suptitle("Guvenilirlik: cizgi kosegene ne kadar yakinsa olasiliklar o kadar dogru")
    fig.tight_layout(); fig.savefig(r / "results" / "spread_calibration.png", dpi=150); plt.close(fig)

    # Emin olmadiginda editore birak: guven esigine gore kapsam ve dogruluk
    pred_cal = balanced_decision(p_cal, classes, priors)
    conf = p_cal.max(axis=1)
    cov_rows = []
    for t in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = conf >= t
        if m.sum() == 0:
            continue
        cov_rows.append({"esik": t, "kapsam": round(float(m.mean()), 4),
                         "dogruluk": round(float((pred_cal[m] == yt[m]).mean()), 4),
                         "f1_macro": round(float(f1_score(yt[m], pred_cal[m], average="macro")), 4)})
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(r / "results" / "spread_confidence_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(cov_df["kapsam"], cov_df["dogruluk"], "o-")
    for _, row in cov_df.iterrows():
        ax.annotate(f">= %{row['esik'] * 100:.0f}", (row["kapsam"], row["dogruluk"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Otomatik karar verilen sarkilarin orani"); ax.set_ylabel("Bu sarkilarda dogruluk")
    ax.set_title("Model emin oldugu sarkilarda ne kadar dogru?\n(geri kalanlar editore birakilir)")
    ax.set_xlim(0, 1.05); ax.set_ylim(0.5, 1); fig.tight_layout()
    fig.savefig(r / "results" / "spread_confidence_coverage.png", dpi=150); plt.close(fig)

    # Kalibre modelle karisiklik matrisi (uygulamada kullanilan karar kurali)
    deployed = scores(te_df["label"], pred_cal)
    plot_confusion(te_df["label"], pred_cal, "Yayilma - kalibre model (test)",
                   r / "results" / "spread_confusion_matrix.png")

    # --- 7) Zaman testi: 2018-2019 ile egit, 2020'de test et ---
    past, fut = df[df["year"] <= 2019], df[df["year"] == 2020]
    temporal = {}
    for fs_name in ["1_sadece_ses", "3_ses_gecmis", "4_yayin_oncesi_tam"]:
        fs = feature_sets[fs_name]
        temporal[fs_name] = scores(fut["label"], make().fit(past[fs], past["label"]).predict(fut[fs]))
        print(f"ZAMAN TESTI {fs_name}: {temporal[fs_name]}")
    temporal["n_train"], temporal["n_test"] = int(len(past)), int(len(fut))

    # --- 8) Ozellik onemi (permutation, test seti) ---
    pi = permutation_importance(best_model, te_df[feats], te_df["label"], scoring="f1_macro",
                                n_repeats=5, random_state=SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=feats)
    home_cols = NEW_GROUPS["ev_ulkesi"]
    imp = pd.concat([imp.drop(home_cols), pd.Series({"ev_ulkesi (toplam)": imp[home_cols].sum()})]).sort_values()
    colors = ["#2171b5" if f in HISTORY else "#fd8d3c" if (f in new_feats or f.startswith("ev_")) else "#9ecae1"
              for f in imp.index]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    imp.plot.barh(ax=ax, color=colors)
    ax.set_title("Ozellik onemi (permutation, F1 dususu)\nmavi: sanatci gecmisi, turuncu: yeni bilgiler, acik: ses")
    fig.tight_layout(); fig.savefig(r / "results" / "spread_feature_importance.png", dpi=150); plt.close(fig)

    # --- 9) Son model: tum veri, sanatciya gore %85 egitim / %15 kalibrasyon ---
    f_i, c_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(df, y, groups))
    final_raw = make().fit(df.iloc[f_i][feats], y.iloc[f_i])
    final = CalibratedClassifierCV(final_raw, method=chosen, cv="prefit").fit(df.iloc[c_i][feats], y.iloc[c_i])
    hist = pd.read_csv(d / "artist_history.csv", keep_default_na=False)
    profiles = artist_profiles(hist, home_levels)

    # Sanatci etkisi grafigi: test sarkilarinin sesi sabit, sanatci profili degisiyor
    curve = []
    probe = te_df.copy()
    for _, pr in profiles.iterrows():
        for col in ["prior_countries", "prior_songs", "prior_mean_spread", "prior_home"]:
            probe[col] = pr[col]
        p = final.predict_proba(add_features(probe, home_levels)[feats])
        curve.append({"profile": pr["profile"], **{c: round(float(p[:, i].mean()), 4)
                                                   for i, c in enumerate(final.classes_)}})
    cdf = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for c, st in [("Yaygin", "o-"), ("Birkac ulke", "^-"), ("Tek ulke", "s--")]:
        ax.plot(cdf["profile"], cdf[c], st, label=c)
    ax.set_xlabel("Sanatcinin daha once listeye girdigi ulke sayisi (gercek sanatci profilleri)")
    ax.set_ylabel("Ortalama olasilik (kalibre)"); ax.set_ylim(0, 1); ax.legend()
    ax.set_title("Ayni sesler, farkli sanatci (test sarkilari)")
    fig.tight_layout(); fig.savefig(r / "results" / "spread_artist_effect.png", dpi=150); plt.close(fig)

    out = r / "models" / "spread_model.joblib"
    joblib.dump({"model": final, "features": feats, "classes": list(final.classes_), "priors": priors,
                 "home_levels": home_levels, "profiles": profiles.to_dict(orient="records"),
                 "decision": "argmax(calibrated_probability / class_share)",
                 "label_bins": {"Tek ulke": "1", "Birkac ulke": "2-5", "Yaygin": "6+"}}, out, compress=3)
    shutil.copy(d / "artist_history.csv", r / "models" / "spread_artist_history.csv")
    if (d / "song_library.csv.gz").exists():
        shutil.copy(d / "song_library.csv.gz", r / "models" / "song_library.csv.gz")
    print(f"Kaydedildi: {out} ({out.stat().st_size / 1e6:.1f} MB)")

    metrics = {
        "model": best_name, "feature_set": deploy_set, "feature_set_cv": set_cv, "features": feats, "home_levels": home_levels,
        "best_params": {k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                        for k, v in best_params.items()},
        "cv_f1_macro": round(float(best_cv), 4), "test": deployed, "test_uncalibrated": test,
        "baseline_majority": baseline, "per_class_uncalibrated": per_class.to_dict(orient="index"),
        "feature_gain": gain_rows, "calibration": calibration,
        "confidence_coverage": cov_rows, "temporal": temporal, "artist_effect": curve,
        "n_train": int(len(tr_df)), "n_test": int(len(te_df)),
        "class_share": {k: round(v, 4) for k, v in priors.items()},
    }
    cov = d / "spread_coverage.json"
    if cov.exists():
        metrics["coverage"] = json.loads(cov.read_text(encoding="utf-8"))
    (r / "results" / "spread_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    print("Kaydedildi: results/spread_metrics.json, spread_*.png/csv")


if __name__ == "__main__":
    main()
