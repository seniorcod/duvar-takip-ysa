"""
sim_models.py - Girdi karşılaştırması ve simülasyon için 2 / 4 / 24 girdili ÇKA modelleri.

Kontrollü karşılaştırma: üç model de AYNI mimari ve parametrelerle eğitilir
(48 gizli nöron, λ=0.1, α=0.5, sigmoid, 300 epoch). Fark yalnızca girdidir:
  * 24 girdi : 24 ultrasonik sensörün ham okumaları            -> 24-48-4
  * 4 girdi  : ön/sol/sağ/arka özet mesafe (15 fiziksel sensör) -> 4-48-4
  * 2 girdi  : ön/sol özet mesafe (8 fiziksel sensör)           -> 2-48-4
Özet mesafe = ilgili yaydaki sensörlerin minimumu (veri setinin sensor_readings_4/2
dosyalarındaki tanım; yaylar sim_core.py'de, veriden birebir doğrulandı).

Kayıtlı modeller (results/sim_model_{n}.joblib) bir meta dosyasıyla birlikte saklanır
(mimari, veri dosyasının SHA-256 özeti, scikit-learn sürümü). Yüklerken bunlar güncel
ayar ve veriyle karşılaştırılır; uyuşmazsa model yeniden eğitilir.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from ysa_core import CLASSES, MLPConfig, build_mlp

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
SIM_CFG = MLPConfig(hidden=(48,), lr=0.1, momentum=0.5, epochs=300)
INPUTS = (2, 4, 24)
INPUT_INFO = {
    2: {"name": "2 girdi", "desc": "ön + sol özet mesafe", "sensors": 8},
    4: {"name": "4 girdi", "desc": "ön/sol/sağ/arka özet mesafe", "sensors": 15},
    24: {"name": "24 girdi", "desc": "24 ham sensör okuması", "sensors": 24},
}


def data_file(n):
    return ROOT / "data" / f"sensor_readings_{n}.data"


def load_inputs(n):
    """n girdili veri dosyasını okur. Dönen: X (5456, n), y (5456,)."""
    d = pd.read_csv(data_file(n), header=None)
    X = d.iloc[:, :n].to_numpy(float)
    y = d.iloc[:, n].str.strip().map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError(f"{data_file(n).name}: beklenmeyen sınıf etiketi")
    return X, y


def _sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _meta(n, cfg):
    return {"inputs": n, "config": cfg.to_dict(), "data_sha256": _sha256(data_file(n)),
            "sklearn": sklearn.__version__}


def load_or_train(model_path, n, cfg, retrain=False):
    """Kayıtlı model güncel ayar + veri + sklearn sürümüyle uyumluysa yükler, değilse eğitir."""
    import warnings
    model_path = Path(model_path)
    meta_path = model_path.with_suffix(".meta.json")
    want = _meta(n, cfg)
    if not retrain and model_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == want:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    return joblib.load(model_path)
            except Exception:
                pass
    X, y = load_inputs(n)
    model = build_mlp(cfg).fit(X, y)
    joblib.dump(model, model_path)
    meta_path.write_text(json.dumps(want, indent=2))
    return model


def get_models(retrain=False):
    """Simülasyonda kullanılan üç model (aynı mimari, farklı girdi)."""
    RES.mkdir(exist_ok=True)
    return {n: load_or_train(RES / f"sim_model_{n}.joblib", n, SIM_CFG, retrain) for n in INPUTS}
