"""
ysa_core.py - Wall-Following Robot Navigation projesinin çekirdek modülü.

Ders: Yapay Sinir Ağlarına Giriş (Dr. Öğr. Üyesi Betül Uzbaş)
Öğrenci: Yusuf Ziya Taşkın

İçerik
------
1. Veri yükleme            -> load_data()
2. Model kurma             -> build_mlp(), build_single_layer()
3. Dört deney senaryosu    -> run_scenario()
     - "train"   : Eğitim verisini test olarak kullanma
     - "cv5"     : 5-fold cross validation
     - "cv10"    : 10-fold cross validation
     - "split80" : %80-%20 ayırma, 5 farklı rastgele ayırma
4. Metrikler               -> compute_metrics()

Ağın yapısı (scikit-learn MLPClassifier) ve ders notlarıyla ilişkisi:
    Gizli katmanlar  : sigmoid aktivasyon (activation="logistic")       -> derstekiyle aynı
    Öğrenme          : mini-batch SGD + klasik momentum
                       ΔW(t) = -λ·∂E/∂W + α·ΔW(t-1)                     -> derstekiyle aynı mantık
                       λ -> learning_rate_init, α -> momentum
    Çıkış katmanı    : 4 sınıf için SOFTMAX (derste sigmoid çıkış anlatıldı -> FARKLI)
    Hata fonksiyonu  : çapraz entropi / log-loss (derste kareler toplamı -> FARKLI)
    Düzenlileştirme  : küçük L2 cezası, sklearn `alpha`=1e-4 (derste yok)
NOT: sklearn'deki `alpha` parametresi momentum DEĞİL, L2 düzenlileştirme katsayısıdır.
"""
from __future__ import annotations

import os
import time
import warnings

# paralel işçi süreçlerde de yakınsama uyarılarını gizle
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron, SGDClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# --------------------------------------------------------------------------
# 1. VERİ
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "sensor_readings_24.data"

FEATURES = [f"US{i}" for i in range(1, 25)]
CLASSES = ["Move-Forward", "Slight-Right-Turn", "Sharp-Right-Turn", "Slight-Left-Turn"]
CLASSES_TR = ["İleri Git", "Hafif Sağa Dön", "Keskin Sağa Dön", "Hafif Sola Dön"]
# .names referans açıları: US1=180°, US2=-165°, ..., US13=0°, US19=90°.
# .names metni "US1 önde" dese de veri setinin 4 sensörlü dosyası SD_front = min(US11..US15)
# olduğunu gösterir -> ileri yön 0° (US13), sol +90° (US19), sağ -90° (US7), arka 180° (US1).
SENSOR_ANGLES_DEG = [(180 + 15 * i) % 360 for i in range(24)]

SEED = 42


def load_data(path: str | Path = DATA_FILE):
    """sensor_readings_24.data dosyasını okur. Dönen: X (n,24), y (n,), df."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {path}\n"
            "UCI'den 'sensor_readings_24.data' dosyasını indirip data/ klasörüne koyun.")
    df = pd.read_csv(path, header=None, names=FEATURES + ["Class"])
    df["Class"] = df["Class"].str.strip()
    unknown = set(df["Class"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"Beklenmeyen sınıf etiketleri: {unknown}")
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["Class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return X, y, df


# --------------------------------------------------------------------------
# 2. MODELLER
# --------------------------------------------------------------------------
@dataclass
class MLPConfig:
    hidden: tuple = (24,)          # gizli katman nöron sayıları, örn (48, 24)
    lr: float = 0.1                # λ - öğrenme katsayısı
    momentum: float = 0.9          # α - momentum katsayısı
    epochs: int = 300              # maksimum epoch (iterasyon)
    activation: str = "logistic"   # gizli katmanlarda sigmoid (çıkış: softmax)
    batch_size: int = 32
    early_stopping: bool = False   # True ise %10 doğrulama ile erken durdurma

    def topology(self, n_in: int = 24, n_out: int = 4) -> str:
        return "-".join(str(v) for v in (n_in, *self.hidden, n_out))

    def label(self) -> str:
        return f"{self.topology()} | λ={self.lr} | α={self.momentum} | epoch={self.epochs}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        d["topology"] = self.topology()
        return d


def build_mlp(cfg: MLPConfig, seed: int = SEED) -> Pipeline:
    """Standardizasyon + ÇKA. Ölçekleyici pipeline içinde olduğu için
    her katlamada sadece eğitim verisiyle fit edilir (veri sızıntısı yok)."""
    mlp = MLPClassifier(
        hidden_layer_sizes=tuple(cfg.hidden),
        activation=cfg.activation,
        solver="sgd",
        learning_rate_init=cfg.lr,
        momentum=cfg.momentum,
        nesterovs_momentum=False,      # klasik momentum
        learning_rate="constant",
        batch_size=cfg.batch_size,
        max_iter=cfg.epochs,
        alpha=1e-4,
        early_stopping=cfg.early_stopping,
        n_iter_no_change=30 if cfg.early_stopping else 10_000,
        tol=1e-5,
        shuffle=True,
        random_state=seed,
    )
    return Pipeline([("scaler", StandardScaler()), ("mlp", mlp)])


def build_single_layer(kind: str, seed: int = SEED) -> Pipeline:
    """Tek katmanlı karşılaştırma modelleri (ders: Perceptron / ADALINE)."""
    if kind == "perceptron":
        clf = Perceptron(eta0=0.1, max_iter=1000, tol=1e-4, random_state=seed)
    elif kind == "adaline":
        # ADALINE: doğrusal çıkış + en küçük kareler (delta / LMS) kuralı
        clf = SGDClassifier(loss="squared_error", learning_rate="constant", eta0=1e-3,
                            penalty=None, max_iter=1000, tol=1e-4, random_state=seed)
    else:
        raise ValueError(kind)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


# --------------------------------------------------------------------------
# 3. METRİKLER
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }


# --------------------------------------------------------------------------
# 4. SENARYOLAR
# --------------------------------------------------------------------------
SCENARIOS = {
    "train": "Eğitim verisini test olarak kullanma",
    "cv5": "5-fold cross validation",
    "cv10": "10-fold cross validation",
    "split80": "%80-%20 eğitim-test (5 farklı rastgele ayırma)",
}


@dataclass
class ScenarioResult:
    scenario: str
    model_label: str
    metrics: dict                       # ortalama metrikler
    std: dict                           # katlamalar/ayırmalar arası std
    per_run: list                       # her katlama/ayırma için accuracy
    confusion: np.ndarray               # tüm test tahminlerinin toplamı
    seconds: float
    extra: dict = field(default_factory=dict)


def _fold_iter(scenario: str, X, y, seed: int):
    if scenario == "train":
        idx = np.arange(len(y))
        yield idx, idx
    elif scenario in ("cv5", "cv10"):
        k = 5 if scenario == "cv5" else 10
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        yield from skf.split(X, y)
    elif scenario == "split80":
        idx = np.arange(len(y))
        for r in range(5):
            tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed + r)
            yield tr, te
    else:
        raise ValueError(f"Bilinmeyen senaryo: {scenario}")


def run_scenario(model, scenario: str, X, y, seed: int = SEED, label: str = "",
                 keep_last_model: bool = False, n_jobs: int = -1) -> ScenarioResult:
    """Verilen (fit edilmemiş) modeli seçilen senaryoda değerlendirir."""
    t0 = time.time()

    def _one(tr, te):
        m = clone(model).fit(X[tr], y[tr])
        return m, te, m.predict(X[te])

    # katlamalar birbirinden bağımsız -> tüm CPU çekirdeklerinde paralel
    outs = Parallel(n_jobs=n_jobs)(delayed(_one)(tr, te)
                                   for tr, te in _fold_iter(scenario, X, y, seed))
    runs, cm = [], np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for m, te, pred in outs:
        runs.append(compute_metrics(y[te], pred))
        cm += confusion_matrix(y[te], pred, labels=range(len(CLASSES)))
    last = outs[-1][0]
    keys = runs[0].keys()
    mean = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    std = {k: float(np.std([r[k] for r in runs])) for k in keys}
    res = ScenarioResult(scenario, label, mean, std, [r["accuracy"] for r in runs], cm,
                         time.time() - t0)
    if keep_last_model:
        res.extra["model"] = last
    return res
