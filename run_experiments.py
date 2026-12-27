"""
run_experiments.py - Projenin bütün deneylerini çalıştırır, tablo ve grafik üretir.

Kullanım
    python run_experiments.py            # tüm deneyler (rapordaki sonuçlar)
    python run_experiments.py --best     # sunum: %80-20 senaryosunun kazanan ağı ile eğit + test et
    python run_experiments.py --best --senaryo train|cv5|cv10|split80
    python run_experiments.py --scenarios  # sadece 4. aşama (20 ağ x 4 senaryo)
    python run_experiments.py --quick    # hızlı duman testi (küçük grid, results_quick/ klasörüne yazar)

Deney akışı
    0) Tek katmanlı modeller (Perceptron, ADALINE)  -> doğrusal ayrılabilirlik testi
    1) Topoloji araması      (λ, α sabit)           -> 5-fold CV
    2) λ × α araması          (en iyi topoloji)      -> 5-fold CV
    3) Epoch araması          (en iyi topoloji, λ, α)-> 5-fold CV
    4) Dört senaryo           (20 aday ağ)           -> her ağın fold/ayırma ORTALAMASI,
                                                         her senaryo için ortalaması en iyi ağ
Çıktılar: results/results.json, results/*.csv, results/figures/*.png, results/best_config.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix

from ysa_core import (CLASSES, CLASSES_TR, DATA_FILE, MLPConfig, SCENARIOS, build_mlp,
                      build_single_layer, compute_metrics, load_data, run_scenario, SEED)
import ysa_plots as P

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = OUT / "figures"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    P.plt.close(fig)


def pct(x):
    return round(100 * x, 2)


def result_row(res, cfg=None, **kw):
    row = dict(kw)
    if cfg is not None:
        row.update(topology=cfg.topology(), activation=cfg.activation, lr=cfg.lr, momentum=cfg.momentum, epochs=cfg.epochs)
    row.update(accuracy=pct(res.metrics["accuracy"]), acc_std=pct(res.std["accuracy"]),
               f1_macro=pct(res.metrics["f1_macro"]), kappa=round(res.metrics["kappa"], 4),
               seconds=round(res.seconds, 1))
    return row


# --------------------------------------------------------------------------
def run_all(quick: bool):
    X, y, df = load_data()
    log(f"Veri: {X.shape[0]} örnek, {X.shape[1]} özellik")
    import hashlib
    summary = {"data_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
               "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
               "class_counts": {CLASSES_TR[i]: int((y == i).sum()) for i in range(4)},
               "feature_min": float(X.min()), "feature_max": float(X.max())}
    pd.DataFrame(df[[c for c in df.columns if c != "Class"]].describe().T.round(3)) \
        .to_csv(OUT / "feature_stats.csv")

    base_epochs = 60 if quick else 300
    scr = "cv5"

    # 0) Tek katmanlı modeller ------------------------------------------------
    log("0) Tek katmanlı modeller (10-fold)")
    single = []
    for kind, name in [("perceptron", "Perceptron (tek katman)"),
                       ("adaline", "ADALINE (tek katman)")]:
        r = run_scenario(build_single_layer(kind), "cv10", X, y, label=name)
        single.append(result_row(r, model=name))
        log(f"   {name}: %{pct(r.metrics['accuracy'])}")
    # gizli katmansız ağ = softmax çıkışlı doğrusal model (çok sınıflı lojistik regresyon)
    r = run_scenario(build_mlp(MLPConfig(hidden=(), epochs=base_epochs)), "cv10", X, y)
    single.append(result_row(r, model="Gizli katmansız ağ (softmax çıkış)"))
    log(f"   Gizli katmansız: %{pct(r.metrics['accuracy'])}")

    # 1) Topoloji --------------------------------------------------------------
    topologies = [(12,), (24,), (48,)] if quick else \
        [(6,), (12,), (24,), (48,), (96,), (24, 12), (48, 24), (96, 48)]
    log(f"1) Topoloji araması ({len(topologies)} topoloji, λ=0.1 α=0.9, {scr})")
    topo_rows, all_cfg_scores = [], []
    for h in topologies:
        cfg = MLPConfig(hidden=h, lr=0.1, momentum=0.9, epochs=base_epochs)
        r = run_scenario(build_mlp(cfg), scr, X, y)
        topo_rows.append(result_row(r, cfg))
        all_cfg_scores.append((r.metrics["accuracy"], cfg))
        log(f"   {cfg.topology():>10}: %{pct(r.metrics['accuracy'])} ({r.seconds:.0f}s)")
    topo_df = pd.DataFrame(topo_rows)
    best_h = topologies[int(topo_df["accuracy"].idxmax())]

    # 2) λ × α -----------------------------------------------------------------
    lrs = [0.05, 0.1] if quick else [0.01, 0.05, 0.1, 0.3]
    moms = [0.5, 0.9] if quick else [0.0, 0.5, 0.9]
    log(f"2) λ × α araması (topoloji {best_h})")
    lm_rows = []
    for lr in lrs:
        for m in moms:
            cfg = MLPConfig(hidden=best_h, lr=lr, momentum=m, epochs=base_epochs)
            r = run_scenario(build_mlp(cfg), scr, X, y)
            lm_rows.append(result_row(r, cfg))
            all_cfg_scores.append((r.metrics["accuracy"], cfg))
            log(f"   λ={lr:<5} α={m:<4}: %{pct(r.metrics['accuracy'])}")
    lm_df = pd.DataFrame(lm_rows)
    b = lm_df.loc[lm_df["accuracy"].idxmax()]
    best_lr, best_m = float(b["lr"]), float(b["momentum"])

    # 2b) Aktivasyon fonksiyonu ---------------------------------------------
    acts = ["logistic", "tanh"] if quick else ["logistic", "tanh", "relu"]
    log(f"2b) Aktivasyon karşılaştırması (λ={best_lr}, α={best_m})")
    act_rows = []
    for a in acts:
        cfg = MLPConfig(hidden=best_h, lr=best_lr, momentum=best_m, epochs=base_epochs, activation=a)
        r = run_scenario(build_mlp(cfg), scr, X, y)
        row = result_row(r, cfg); row["activation"] = a
        act_rows.append(row)
        all_cfg_scores.append((r.metrics["accuracy"], cfg))
        log(f"   {a:<9}: %{pct(r.metrics['accuracy'])}")
    act_df = pd.DataFrame(act_rows)
    best_act = acts[int(act_df["accuracy"].idxmax())]

    # 3) Epoch -----------------------------------------------------------------
    epochs_list = [30, 60] if quick else [50, 100, 200, 300, 500]
    log(f"3) Epoch araması (λ={best_lr}, α={best_m}, {best_act})")
    ep_rows = []
    for ep in epochs_list:
        cfg = MLPConfig(hidden=best_h, lr=best_lr, momentum=best_m, epochs=ep, activation=best_act)
        r = run_scenario(build_mlp(cfg), scr, X, y)
        ep_rows.append(result_row(r, cfg))
        all_cfg_scores.append((r.metrics["accuracy"], cfg))
        log(f"   epoch={ep:<4}: %{pct(r.metrics['accuracy'])}")
    ep_df = pd.DataFrame(ep_rows)
    best_ep = int(ep_df.loc[ep_df["accuracy"].idxmax(), "epochs"])

    # Loss eğrileri (tüm veriyle eğitim) - λ ve α etkisi
    curves = {}
    for lr, m in [(best_lr, best_m), (best_lr, 0.0), (0.01, best_m)]:
        cfg = MLPConfig(hidden=best_h, lr=lr, momentum=m, epochs=base_epochs, activation=best_act)
        mdl = build_mlp(cfg).fit(X, y)
        curves[f"λ={lr}, α={m}"] = mdl.named_steps["mlp"].loss_curve_

    # 4) Dört senaryo: her senaryoda 20 ağ, fold ortalamasıyla en iyi ağ ---------
    log(f"4) Senaryolar: {len(SCENARIO_NETWORKS)} ağ x {len(SCENARIOS)} senaryo")
    grid_path = OUT / "scenario_grid.json"
    if grid_path.exists():
        grid_path.unlink()               # tam çalıştırmada ızgara sıfırdan hesaplanır
    grid = run_scenario_grid(X, y, grid_path, SCENARIO_NETWORKS[:3] if quick else None)

    # Grafikler ---------------------------------------------------------------
    save(P.plot_loss_curve(curves), "loss_curves.png")
    save(P.plot_bar(topo_df["topology"], topo_df["accuracy"], topo_df["acc_std"],
                    "Topolojiye göre 5-fold doğruluk (λ=0.1, α=0.9) - eksen %80'den başlar",
                    highlight=int(topo_df["accuracy"].idxmax()), ymin=80, rotate=20), "topology.png")
    save(P.plot_heatmap(lm_df.pivot(index="lr", columns="momentum", values="accuracy"),
                        "Öğrenme katsayısı λ", "Momentum α",
                        f"λ × α - 5-fold doğruluk (%), topoloji {MLPConfig(hidden=best_h).topology()}"), "lr_momentum.png")
    # Sınıf dağılımı
    fig, ax = P.plt.subplots(figsize=(5.6, 3.2), dpi=150)
    counts = [summary["class_counts"][c] for c in CLASSES_TR]
    bars = ax.bar(CLASSES_TR, counts, color=P.PALETTE)
    for bb, c in zip(bars, counts):
        ax.text(bb.get_x() + bb.get_width() / 2, c + 30, f"{c} (%{100*c/sum(counts):.1f})",
                ha="center", fontsize=8)
    ax.set_ylabel("Örnek sayısı"); ax.set_title("Sınıf dağılımı", fontsize=10)
    ax.tick_params(axis="x", labelsize=8); fig.tight_layout(); save(fig, "class_dist.png")

    # Kaydet -------------------------------------------------------------------
    for name, d in [("single_layer", pd.DataFrame(single)), ("topology", topo_df),
                    ("lr_momentum", lm_df), ("activation", act_df), ("epochs", ep_df)]:
        d.to_csv(OUT / f"{name}.csv", index=False)
    results = {"summary": summary, "single_layer": single, "topology": topo_rows,
               "lr_momentum": lm_rows, "activation": act_rows, "epochs": ep_rows, "quick": quick}
    finalize_scenarios(results, grid, X, y)
    log(f"Bitti. Sonuçlar: {OUT}")


# --------------------------------------------------------------------------
# 4) DÖRT SENARYO - HER SENARYODA 20 AĞ
# --------------------------------------------------------------------------
# Her senaryoda aynı 20 aday ağ denenir. Her ağın o senaryodaki başarısı, tüm
# katlamaların / ayırmaların ORTALAMASIDIR. Senaryonun en iyi ağı, ortalama
# doğruluğu en yüksek olan ağdır (eşitlikte ortalama F1, sonra listedeki sıra).
# Adaylar 1-3. aşamalardaki aramaların sonuçlarına göre seçilmiştir: farklı
# genişlik/derinlikte topolojiler, λ ∈ {0.05, 0.1, 0.3}, α ∈ {0.5, 0.9},
# epoch ∈ {200, 300, 500}; aktivasyon sigmoid (derste anlatılan, 2b'de en iyi).
SCENARIO_NETWORKS = [
    # (gizli katmanlar, λ, α, epoch)
    ((12,), 0.1, 0.5, 300),
    ((24,), 0.1, 0.5, 300),
    ((24,), 0.1, 0.9, 300),
    ((24,), 0.3, 0.5, 300),
    ((48,), 0.05, 0.5, 300),
    ((48,), 0.1, 0.5, 300),
    ((48,), 0.1, 0.9, 300),
    ((48,), 0.3, 0.5, 300),
    ((48,), 0.1, 0.5, 200),
    ((48,), 0.1, 0.5, 500),
    ((96,), 0.1, 0.5, 300),
    ((96,), 0.05, 0.9, 300),
    ((96,), 0.1, 0.9, 300),
    ((96,), 0.1, 0.5, 500),
    ((24, 12), 0.1, 0.5, 300),
    ((48, 24), 0.1, 0.5, 300),
    ((48, 24), 0.1, 0.9, 300),
    ((96, 48), 0.1, 0.5, 300),
    ((96, 48), 0.05, 0.9, 300),
    ((96, 48), 0.1, 0.5, 500),
]


def _fit_eval(cfg, tr, te, X, y):
    m = build_mlp(cfg).fit(X[tr], y[tr])
    pred = m.predict(X[te])
    return compute_metrics(y[te], pred), confusion_matrix(y[te], pred, labels=range(4))


def run_scenario_grid(X, y, out_json, nets=None):
    """20 ağ x 4 senaryo. Ağ başına ilerleme diske yazılır (yarıda kalırsa devam eder)."""
    nets = nets or SCENARIO_NETWORKS
    from ysa_core import _fold_iter
    done = json.loads(out_json.read_text()) if out_json.exists() else {}
    folds = {sc: list(_fold_iter(sc, X, y, SEED)) for sc in SCENARIOS}
    for i, (h, lr, mom, ep) in enumerate(nets, 1):
        key = str(i)
        if key in done:
            continue
        cfg = MLPConfig(hidden=h, lr=lr, momentum=mom, epochs=ep)
        t0 = time.time()
        jobs = [(sc, tr, te) for sc in SCENARIOS for tr, te in folds[sc]]
        outs = Parallel(n_jobs=-1)(delayed(_fit_eval)(cfg, tr, te, X, y) for _, tr, te in jobs)
        rec = {"network": i, "config": cfg.to_dict(), "scenarios": {}}
        for sc in SCENARIOS:
            runs = [o for (s, _, _), o in zip(jobs, outs) if s == sc]
            mets = [r[0] for r in runs]
            rec["scenarios"][sc] = {
                "mean": {k: float(np.mean([m[k] for m in mets])) for k in mets[0]},
                "std": {k: float(np.std([m[k] for m in mets])) for k in mets[0]},
                "per_run_accuracy": [float(m["accuracy"]) for m in mets],
                "confusion": np.sum([r[1] for r in runs], axis=0).tolist()}
        done[key] = rec
        out_json.write_text(json.dumps(done, indent=1))
        acc = "  ".join(f"{sc}=%{100*rec['scenarios'][sc]['mean']['accuracy']:.2f}" for sc in SCENARIOS)
        log(f"   Ağ {i:>2} {cfg.label():<45} {acc}  ({time.time()-t0:.0f}s)")
    return done


def select_best(grid):
    """Her senaryo için ortalama doğruluğu en yüksek ağ (eşitlik: F1, sonra sıra)."""
    best = {}
    for sc in SCENARIOS:
        recs = sorted(grid.values(), key=lambda r: (-r["scenarios"][sc]["mean"]["accuracy"],
                                                   -r["scenarios"][sc]["mean"]["f1_macro"],
                                                   r["network"]))
        best[sc] = recs[0]
    return best



def finalize_scenarios(results, grid, X, y):
    """Senaryo ızgarasından: en iyi ağları seç, konfüzyon matrislerini çiz,
    10-fold'un en iyisini final model yap, results.json alanlarını güncelle."""
    best = select_best(grid)
    rows, wide = [], []
    for rec in sorted(grid.values(), key=lambda r: r["network"]):
        c = rec["config"]
        w = {"network": rec["network"], "topology": c["topology"], "lr": c["lr"],
             "momentum": c["momentum"], "epochs": c["epochs"]}
        for sc in SCENARIOS:
            m, sd = rec["scenarios"][sc]["mean"], rec["scenarios"][sc]["std"]
            rows.append({"scenario": sc, "network": rec["network"], "topology": c["topology"],
                         "activation": c["activation"], "lr": c["lr"], "momentum": c["momentum"],
                         "epochs": c["epochs"], "accuracy": pct(m["accuracy"]),
                         "acc_std": pct(sd["accuracy"]), "f1_macro": pct(m["f1_macro"]),
                         "kappa": round(m["kappa"], 4)})
            w[sc] = pct(m["accuracy"])
        wide.append(w)
    pd.DataFrame(rows).to_csv(OUT / "scenarios_all.csv", index=False)
    pd.DataFrame(wide).to_csv(OUT / "scenario_grid_wide.csv", index=False)

    scen_best = {}
    for sc, rec in best.items():
        r = rec["scenarios"][sc]
        cfg = rec["config"]
        scen_best[sc] = {"network": rec["network"], "config": cfg,
                         "metrics": {k: (round(v, 4) if k == "kappa" else pct(v)) for k, v in r["mean"].items()},
                         "std": {k: pct(v) for k, v in r["std"].items()},
                         "per_run_accuracy": [pct(a) for a in r["per_run_accuracy"]],
                         "confusion": r["confusion"]}
        save(P.plot_confusion(np.array(r["confusion"]),
                              f"{SCENARIOS[sc]} - Ağ {rec['network']}\n{cfg['topology']}, λ={cfg['lr']}, "
                              f"α={cfg['momentum']}, epoch={cfg['epochs']}"), f"cm_{sc}.png")
        log(f"   En iyi [{sc}]: Ağ {rec['network']} {cfg['topology']} λ={cfg['lr']} α={cfg['momentum']} "
            f"epoch={cfg['epochs']} -> %{pct(r['mean']['accuracy'])} ± {pct(r['std']['accuracy'])}")

    # Final model: 10-fold'un en iyi ağı, tüm veriyle eğitilir
    fc = scen_best["cv10"]["config"]
    final_cfg = MLPConfig(hidden=tuple(fc["hidden"]), lr=fc["lr"], momentum=fc["momentum"],
                          epochs=fc["epochs"], activation=fc["activation"], batch_size=fc["batch_size"])
    final = build_mlp(final_cfg).fit(X, y)
    joblib.dump(final, OUT / "final_model.joblib")
    (OUT / "best_config.json").write_text(json.dumps(final_cfg.to_dict(), indent=2))
    save(P.plot_network(final, title=f"En iyi ağ (10-fold): {final_cfg.topology()}"), "network.png")
    single = results["single_layer"]
    names = [s["model"].replace(" (tek katman)", "").replace(" (softmax çıkış)", "")
             for s in single] + [f"ÇKA {final_cfg.topology()}"]
    save(P.plot_bar(names, [s["accuracy"] for s in single] + [scen_best["cv10"]["metrics"]["accuracy"]],
                    [s["acc_std"] for s in single] + [scen_best["cv10"]["std"]["accuracy"]],
                    "Tek katman vs. ÇKA (10-fold CV)", highlight=len(names) - 1), "single_vs_mlp.png")
    i = int(np.where(y == 2)[0][0])
    save(P.plot_robot(X[i], pred=int(final.predict(X[i:i + 1])[0]), true=int(y[i])), "robot_example.png")

    results.update(scenarios_all=rows, scenario_best=scen_best, final_config=final_cfg.to_dict(),
                   scenario_networks=[{"network": n + 1, "hidden": list(h), "lr": lr, "momentum": m,
                                       "epochs": e} for n, (h, lr, m, e) in enumerate(SCENARIO_NETWORKS)
                                      if str(n + 1) in grid])
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return results


def run_scenarios_only():
    """Sadece 4. aşama: 20 ağ x 4 senaryo (1-3. aşamaların sonuçları korunur)."""
    X, y, _ = load_data()
    results = json.loads((OUT / "results.json").read_text())
    log(f"4) Senaryolar: {len(SCENARIO_NETWORKS)} ağ x {len(SCENARIOS)} senaryo")
    grid = run_scenario_grid(X, y, OUT / "scenario_grid.json")
    finalize_scenarios(results, grid, X, y)
    log(f"Bitti. Sonuçlar: {OUT}")


# --------------------------------------------------------------------------
def run_best(scenario="split80"):
    """Sunum modu: seçilen senaryonun KAZANAN ağını (rapordaki Tablo 7) o senaryonun
    protokolüyle eğitir ve test eder. Aynı katlamalar ve tohum -> rapordaki değerin aynısı."""
    X, y, _ = load_data()
    res_path = OUT / "results.json"
    if not res_path.exists():
        sys.exit("Önce 'python run_experiments.py' ile deneyleri çalıştırın.")
    sb = json.loads(res_path.read_text())["scenario_best"][scenario]
    c = sb["config"]
    cfg = MLPConfig(hidden=tuple(c["hidden"]), lr=c["lr"], momentum=c["momentum"],
                    epochs=c["epochs"], activation=c["activation"], batch_size=c["batch_size"])
    print(f"\nSenaryo      : {SCENARIOS[scenario]}")
    print(f"Kazanan ağ   : Ağ {sb.get('network', '?')} - {cfg.label()}\n")
    r = run_scenario(build_mlp(cfg), scenario, X, y, label=cfg.label())
    print(f"Süre: {r.seconds:.1f} s")
    if len(r.per_run) > 1:
        lbl = "Katlama" if scenario.startswith("cv") else "Ayırma"
        print(f"{lbl} başına doğruluk: " + ", ".join(f"%{100*a:.2f}" for a in r.per_run))
    sd = f" ± {100*r.std['accuracy']:.2f}" if r.std["accuracy"] else ""
    print(f"Doğruluk: %{100*r.metrics['accuracy']:.2f}{sd}   (raporda: %{sb['metrics']['accuracy']:.2f})")
    print(f"F1 (macro): %{100*r.metrics['f1_macro']:.2f}   Kappa: {r.metrics['kappa']:.4f}\n")
    print("Konfüzyon matrisi (tüm test tahminlerinin toplamı; satır=gerçek, sütun=tahmin):")
    print(pd.DataFrame(r.confusion, index=CLASSES_TR, columns=CLASSES_TR).to_string())
    rec = r.confusion.diagonal() / r.confusion.sum(axis=1)
    print("\nSınıf bazında duyarlılık: " + ", ".join(f"{c} %{100*v:.2f}" for c, v in zip(CLASSES_TR, rec)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", action="store_true",
                    help="Seçilen senaryonun kazanan ağını eğit + test et (sunum)")
    ap.add_argument("--senaryo", choices=list(SCENARIOS), default="split80",
                    help="--best için senaryo: train, cv5, cv10, split80 (varsayılan split80)")
    ap.add_argument("--quick", action="store_true", help="Küçük grid ile hızlı test")
    ap.add_argument("--scenarios", action="store_true",
                    help="Sadece 4. aşama: 20 ağ x 4 senaryo (1-3. aşama sonuçları korunur)")
    a = ap.parse_args()
    if a.quick:
        # hızlı test, rapordaki sonuçların (results/) üzerine YAZMASIN
        OUT = ROOT / "results_quick"
        FIG = OUT / "figures"
    OUT.mkdir(exist_ok=True)
    if a.best:
        run_best(a.senaryo)
    elif a.scenarios:
        run_scenarios_only()
    else:
        run_all(a.quick)
