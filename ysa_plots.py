"""ysa_plots.py - Rapor, sunum ve GUI için ortak grafik fonksiyonları."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ysa_core import CLASSES_TR, SENSOR_ANGLES_DEG

ACCENT = "#2563eb"
PALETTE = ["#2563eb", "#16a34a", "#dc2626", "#f59e0b"]   # sınıf renkleri


def plot_confusion(cm: np.ndarray, title: str = "", ax=None):
    """Satır: gerçek sınıf, sütun: tahmin. Hücrede adet + satır yüzdesi."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    row = cm.sum(axis=1, keepdims=True).clip(min=1)
    pct = cm / row
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{pct[i, j]*100:.1f}%", ha="center", va="center",
                    fontsize=8, color="white" if pct[i, j] > 0.55 else "#111")
    ax.set_xticks(range(len(CLASSES_TR)), CLASSES_TR, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES_TR)), CLASSES_TR, fontsize=8)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    if title:
        ax.set_title(title, fontsize=10)
    if own:
        fig.tight_layout()
        return fig


def plot_network(model_or_shape, max_show: int = 12, title: str = ""):
    """Ağ topolojisini çizer. Fit edilmiş pipeline verilirse bağlantılar
    ağırlığa göre renklenir (mavi +, kırmızı -; kalınlık |w|)."""
    coefs = None
    if isinstance(model_or_shape, (list, tuple)):
        sizes = list(model_or_shape)
    else:
        mlp = model_or_shape.named_steps["mlp"]
        coefs = mlp.coefs_
        sizes = [coefs[0].shape[0]] + [c.shape[1] for c in coefs]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.axis("off")
    n_layers = len(sizes)
    xs = np.linspace(0, 1, n_layers)
    pos = []
    for li, n in enumerate(sizes):
        shown = list(range(n)) if n <= max_show else \
            list(range(max_show // 2)) + list(range(n - max_show // 2, n))
        if n > max_show:   # ortada "⋮" için bir boş yer bırak
            slots = list(np.linspace(0.92, 0.08, len(shown) + 1))
            ys = slots[:max_show // 2] + slots[max_show // 2 + 1:]
        else:
            ys = np.linspace(0.92, 0.08, len(shown)) if len(shown) > 1 else [0.5]
        pos.append(dict(zip(shown, ys)))

    for li in range(n_layers - 1):
        W = coefs[li] if coefs is not None else None
        wmax = np.abs(W).max() if W is not None else 1
        for i, yi in pos[li].items():
            for j, yj in pos[li + 1].items():
                if W is None:
                    c, lw, a = "#9ca3af", 0.4, 0.5
                else:
                    w = W[i, j]
                    c = "#2563eb" if w > 0 else "#dc2626"
                    lw, a = 0.2 + 2.0 * abs(w) / wmax, 0.15 + 0.7 * abs(w) / wmax
                ax.plot([xs[li], xs[li + 1]], [yi, yj], color=c, lw=lw, alpha=a, zorder=1)

    names = ["Giriş"] + [f"Gizli {k}" for k in range(1, n_layers - 1)] + ["Çıkış"]
    for li, n in enumerate(sizes):
        color = "#f3f4f6" if li == 0 else ("#fde68a" if li == n_layers - 1 else "#bfdbfe")
        for i, yi in pos[li].items():
            ax.scatter(xs[li], yi, s=170, color=color, edgecolor="#374151", zorder=3)
            if li == 0:
                ax.text(xs[li] - 0.03, yi, f"US{i+1}", ha="right", va="center", fontsize=6)
            if li == n_layers - 1:
                ax.text(xs[li] + 0.03, yi, CLASSES_TR[i], ha="left", va="center", fontsize=7)
        if n > max_show:
            ax.text(xs[li], 0.5, "⋮", ha="center", va="center", fontsize=16)
        ax.text(xs[li], 1.0, f"{names[li]}\n({n} nöron)", ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-0.12, 1.2)
    ax.set_ylim(0, 1.1)
    if title:
        ax.set_title(title, fontsize=10, pad=18)
    fig.tight_layout()
    return fig


def plot_loss_curve(curves: dict, title: str = "Eğitim hatası (loss) - epoch"):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for (name, curve), c in zip(curves.items(), PALETTE * 3):
        ax.plot(range(1, len(curve) + 1), curve, label=name, color=c, lw=1.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log-loss")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_heatmap(table, row_label, col_label, title, fmt="{:.2f}"):
    """table: pandas DataFrame (satır x sütun) - accuracy % değerleri."""
    fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=150)
    v = table.to_numpy(dtype=float)
    im = ax.imshow(v, cmap="Blues", aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            norm = (v[i, j] - np.nanmin(v)) / max(np.nanmax(v) - np.nanmin(v), 1e-9)
            ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm > 0.45 else "#111")
    ax.set_xticks(range(v.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(v.shape[0]), [str(r) for r in table.index])
    ax.set_xlabel(col_label)
    ax.set_ylabel(row_label)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_bar(names, values, errs=None, title="", ylabel="Doğruluk (%)", highlight=None,
             ymin=0, rotate=0):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    colors = ["#9ca3af"] * len(names)
    if highlight is not None:
        colors[highlight] = ACCENT
    bars = ax.bar(names, values, yerr=errs, color=colors, capsize=3)
    errs_ = list(errs) if errs is not None else [0] * len(values)
    for b, v, e in zip(bars, values, errs_):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + e + (105 - ymin) * 0.015, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(ymin, 100 if ymin else 105)
    if rotate:
        ax.tick_params(axis="x", rotation=rotate)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_robot(sample: np.ndarray, pred: int | None = None, true: int | None = None,
               proba: np.ndarray | None = None):
    """24 ultrasonik sensörü robotun etrafında gösterir (ön = yukarı, sol = sol).
    Referans açı 0° = ileri (US13), +90° = sol (US19)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=150, subplot_kw={"projection": "polar"})
    th = np.deg2rad([(90 + a) % 360 for a in SENSOR_ANGLES_DEG])
    r = np.clip(sample, 0, 5)
    ax.bar(th, r, width=np.deg2rad(13), color=ACCENT, alpha=0.55, edgecolor="#1e3a8a")
    for k, name in ((12, "US13 (ön)"), (18, "US19 (sol)"), (6, "US7 (sağ)"), (0, "US1 (arka)")):
        ax.text(th[k], 5.25, name, ha="center", va="center", fontsize=7, color="#374151")
    ax.set_ylim(0, 5.6)
    ax.set_yticks([1, 2, 3, 4, 5], ["1m", "2m", "3m", "4m", "5m"], fontsize=6)
    ax.set_xticks([])
    ax.scatter([0], [0], s=420, color="#111827", zorder=5)
    ax.annotate("", xy=(np.pi / 2, 1.2), xytext=(np.pi / 2, 0.0),
                arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=2.5))
    t = "Sensör okumaları (ön = yukarı)"
    if pred is not None:
        t = f"Tahmin: {CLASSES_TR[pred]}"
        if true is not None:
            t += f"\nGerçek: {CLASSES_TR[true]} {'✓' if pred == true else '✗'}"
    ax.set_title(t, fontsize=9, pad=12)
    fig.tight_layout()
    return fig
