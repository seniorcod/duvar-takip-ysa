"""
check_artifacts.py - Kayıtlı sonuçların ve modellerin güncel veri ve ayarlarla uyumunu denetler.

Kullanım: python check_artifacts.py      (sorun yoksa çıkış kodu 0)

Denetimler
  1. Veri dosyası, sonuçlar üretilirken kullanılan veriyle aynı mı? (SHA-256)
  2. scenario_grid.json'daki 20 ağ, koddaki SCENARIO_NETWORKS listesiyle aynı mı?
  3. results.json'daki her senaryonun kazananı, ızgaradan seçim kuralıyla yeniden
     hesaplanan kazananla aynı mı? (ortalama doğruluk, eşitlikte F1, sonra sıra)
  4. best_config.json = 10-fold kazananı mı?
  5. final_model.joblib bu ayarlarla mı eğitilmiş? (katman boyutları, epoch, λ, α)
  6. Simülasyon modelleri meta dosyalarıyla güncel veri/ayar/sklearn sürümüne uyuyor mu?
  7. Rapordaki grafik dosyaları mevcut mu?
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib

from run_experiments import SCENARIO_NETWORKS, select_best
from sim_models import INPUTS, RES, SIM_CFG, _meta
from ysa_core import DATA_FILE, SCENARIOS

ok = True


def check(cond, msg):
    global ok
    print(("  OK   " if cond else "  HATA ") + msg)
    ok &= bool(cond)


results = json.loads((RES / "results.json").read_text())
grid = json.loads((RES / "scenario_grid.json").read_text())

print("1) Veri")
check(hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() == results["summary"].get("data_sha256"),
      "sensor_readings_24.data sonuçların üretildiği veriyle aynı")

print("2) Aday ağlar")
check(len(grid) == len(SCENARIO_NETWORKS), f"ızgarada {len(grid)} ağ var (kodda {len(SCENARIO_NETWORKS)})")
for i, (h, lr, m, ep) in enumerate(SCENARIO_NETWORKS, 1):
    c = grid[str(i)]["config"]
    if (tuple(c["hidden"]), c["lr"], c["momentum"], c["epochs"]) != (h, lr, m, ep):
        check(False, f"Ağ {i} ızgara ile kod arasında farklı")
        break
else:
    check(True, "20 ağın ayarları kod ile aynı")

print("3) Senaryo kazananları")
best = select_best(grid)
for sc in SCENARIOS:
    check(results["scenario_best"][sc]["network"] == best[sc]["network"],
          f"{sc:8}: results.json Ağ {results['scenario_best'][sc]['network']} = yeniden seçim Ağ {best[sc]['network']}")

print("4) best_config.json")
bc = json.loads((RES / "best_config.json").read_text())
w = results["scenario_best"]["cv10"]["config"]
check(all(bc[k] == w[k] for k in ("hidden", "lr", "momentum", "epochs", "activation")),
      f"best_config = 10-fold kazananı ({w['topology']})")

print("5) final_model.joblib")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fm = joblib.load(RES / "final_model.joblib").named_steps["mlp"]
check(list(fm.hidden_layer_sizes) == bc["hidden"] and fm.max_iter == bc["epochs"]
      and fm.learning_rate_init == bc["lr"] and fm.momentum == bc["momentum"],
      f"final model ayarları best_config ile aynı ({'-'.join(map(str, [24, *fm.hidden_layer_sizes, 4]))})")

print("6) Simülasyon modelleri")
for n in INPUTS:
    mp = RES / f"sim_model_{n}.joblib"
    meta = mp.with_suffix(".meta.json")
    check(meta.exists() and json.loads(meta.read_text()) == _meta(n, SIM_CFG),
          f"sim_model_{n}: veri/ayar/sklearn sürümü güncel")

print("7) Grafikler")
need = ["class_dist", "single_vs_mlp", "topology", "lr_momentum", "loss_curves", "network",
        "cm_train", "cm_cv5", "cm_cv10", "cm_split80", "inputs_comparison", "sim_trails",
        "sim_noise", "sim_fail_echo", "sim_fail_stuck"]
missing = [f for f in need if not (RES / "figures" / f"{f}.png").exists()]
check(not missing, "tüm grafikler mevcut" if not missing else f"eksik: {missing}")

print("\nSONUÇ:", "her şey tutarlı" if ok else "UYUMSUZLUK VAR")
sys.exit(0 if ok else 1)
