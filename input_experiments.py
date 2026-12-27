"""
input_experiments.py - Girdi karşılaştırması ve zamansal blok doğrulama (çevrimdışı).

1) Kontrollü girdi karşılaştırması: 2-48-4, 4-48-4, 24-48-4 (aynı λ, α, epoch, tohum),
   aynı katlamalarla 10-fold ve 5-fold çapraz doğrulama (karıştırılmış, katmanlı).
2) Zamansal blok doğrulama: veri robotun kayıt sırasıyla (9 Hz) art arda gelir. Veri
   KARIŞTIRILMADAN 5 ardışık bloğa bölünür; her turda 4 blokla eğitilip kalan blokla test
   edilir. Rastgele 5-fold ile karşılaştırılarak komşu örneklerin eğitim ve teste birlikte
   düşmesinin (sızıntı) başarıyı ne kadar yükselttiği ölçülür.

Kullanım: python input_experiments.py   -> results/inputs/*.json|csv, results/figures/inputs_*.png
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold

from sim_models import INPUTS, INPUT_INFO, SIM_CFG, load_inputs
from ysa_core import SEED, build_mlp, compute_metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "inputs"
FIG = ROOT / "results" / "figures"
SCHEMES = {
    "cv10": "10-fold (karıştırılmış)",
    "cv5": "5-fold (karıştırılmış)",
    "block5": "5 zamansal blok (karıştırılmamış)",
}


def splits(scheme, X, y):
    if scheme == "cv10":
        return list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y))
    if scheme == "cv5":
        return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    if scheme == "block5":
        return list(KFold(5, shuffle=False).split(X, y))
    raise ValueError(scheme)


def fit_eval(n, tr, te):
    X, y = load_inputs(n)
    m = build_mlp(SIM_CFG).fit(X[tr], y[tr])
    p = m.predict(X[te])
    return compute_metrics(y[te], p), confusion_matrix(y[te], p, labels=range(4)), \
        np.bincount(y[te], minlength=4).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _, y = load_inputs(24)
    jobs = [(n, sc, tr, te) for n in INPUTS for sc in SCHEMES for tr, te in splits(sc, *load_inputs(n))]
    outs = Parallel(n_jobs=-1)(delayed(fit_eval)(n, tr, te) for n, sc, tr, te in jobs)
    res, rows = {}, []
    for n in INPUTS:
        res[n] = {}
        for sc in SCHEMES:
            got = [o for (nn, s, _, _), o in zip(jobs, outs) if nn == n and s == sc]
            mets = [g[0] for g in got]
            r = {"mean": {k: float(np.mean([m[k] for m in mets])) for k in mets[0]},
                 "std": {k: float(np.std([m[k] for m in mets])) for k in mets[0]},
                 "per_fold_accuracy": [float(m["accuracy"]) for m in mets],
                 "confusion": np.sum([g[1] for g in got], axis=0).tolist(),
                 "test_class_counts": [g[2] for g in got]}
            res[n][sc] = r
            rows.append({"girdi": n, "fiziksel_sensor": INPUT_INFO[n]["sensors"],
                         "topoloji": f"{n}-48-4", "sema": sc,
                         "dogruluk": round(100 * r["mean"]["accuracy"], 2),
                         "std": round(100 * r["std"]["accuracy"], 2),
                         "f1_macro": round(100 * r["mean"]["f1_macro"], 2),
                         "kappa": round(r["mean"]["kappa"], 4)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "input_comparison.csv", index=False)
    # blokların sınıf dağılımı (zamansal bölmenin yorumlanması için)
    blocks = [np.bincount(y[te], minlength=4).tolist() for _, te in splits("block5", y.reshape(-1, 1), y)]
    summary = {"config": SIM_CFG.to_dict(), "schemes": SCHEMES, "results": res,
               "block_class_counts": blocks}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(df.to_string(index=False))
    print("Blok sınıf dağılımları:", blocks)

    # Grafik: girdi tipine göre üç şema
    fig, ax = plt.subplots(figsize=(6.6, 3.8), dpi=150)
    w = 0.26
    colors = {"cv10": "#2563eb", "cv5": "#93c5fd", "block5": "#f59e0b"}
    for i, sc in enumerate(SCHEMES):
        v = [res[n][sc]["mean"]["accuracy"] * 100 for n in INPUTS]
        e = [res[n][sc]["std"]["accuracy"] * 100 for n in INPUTS]
        xs = np.arange(len(INPUTS)) + (i - 1) * w
        ax.bar(xs, v, w, yerr=e, capsize=3, color=colors[sc], label=SCHEMES[sc])
        for x, vv, ee in zip(xs, v, e):
            ax.text(x, vv + ee + 0.6, f"{vv:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(INPUTS)),
                  [f"{n}-48-4\n({INPUT_INFO[n]['sensors']} fiziksel sensör)" for n in INPUTS], fontsize=8)
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(40, 106)
    ax.set_title("Girdi tipine göre doğruluk (aynı mimari) - eksen %40'tan başlar", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "inputs_comparison.png", bbox_inches="tight")
    print(f"Bitti ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
