"""
app.py - Wall-Following Robot ÇKA arayüzü (Streamlit)

Çalıştırma:  streamlit run app.py

Sekmeler
  1. Eğit & Test   : topoloji, λ, α, epoch ve senaryo seç -> eğit, sonuçları gör
  2. Ağ Görünümü   : eğitilen ağın topolojisi ve ağırlıkları
  3. Robot Demo    : test örneği seç -> 24 sensör + ağın kararı
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from ysa_core import (CLASSES_TR, MLPConfig, SCENARIOS, SEED, build_mlp, load_data,
                      run_scenario)
import ysa_plots as P

ROOT = Path(__file__).resolve().parent


def show(fig):
    """Grafiği göster ve bellekten sil (aksi halde her yeniden çizimde birikir)."""
    st.pyplot(fig)
    P.plt.close(fig)
st.set_page_config(page_title="YSA - Duvar Takip Eden Robot", page_icon="🤖", layout="wide")


@st.cache_data
def get_data():
    X, y, _ = load_data()
    return X, y


def load_best_configs():
    """Her senaryonun en iyi ağı (results.json -> scenario_best). Rapordaki Tablo 7 ile aynı.
    Dosya yoksa final modelin ayarları (best_config.json) tüm senaryolar için kullanılır."""
    res_p, cfg_p = ROOT / "results" / "results.json", ROOT / "results" / "best_config.json"
    final = json.loads(cfg_p.read_text()) if cfg_p.exists() else \
        {"hidden": [96, 48], "lr": 0.1, "momentum": 0.5, "epochs": 300}
    best = {sc: {"network": None, **final} for sc in SCENARIOS}
    if res_p.exists():
        sb = json.loads(res_p.read_text()).get("scenario_best", {})
        for sc, v in sb.items():
            best[sc] = {"network": v.get("network"), **v["config"]}
    return best


def as_widgets(c):
    return {"h_txt": ",".join(map(str, c["hidden"])), "lr": float(c["lr"]),
            "mom": float(c["momentum"]), "ep": int(c["epochs"])}


X, y = get_data()
BEST = load_best_configs()

st.title("🤖 Duvar Takip Eden Robot — Çok Katmanlı Algılayıcı (ÇKA)")
st.caption("Yapay Sinir Ağlarına Giriş · Yusuf Ziya Taşkın · "
           f"Veri: UCI Wall-Following Robot Navigation ({len(y)} örnek, 24 sensör, 4 sınıf)")

# ---------------- Kenar çubuğu: parametreler ----------------
# İlk açılış: senaryo %80-20, kutularda o senaryonun en iyi ağı
st.session_state.setdefault("sc", "split80")
for k, v in as_widgets(BEST[st.session_state["sc"]]).items():
    st.session_state.setdefault(k, v)


def load_best():
    """Düğme geri çağrısı: widget'lar çizilmeden ÖNCE çalışır. SEÇİLİ SENARYONUN en iyi
    ağını kutulara yazar ve eğitimi otomatik başlatmak için bayrak koyar."""
    st.session_state.update(as_widgets(BEST[st.session_state["sc"]]))
    st.session_state["auto_run"] = True


with st.sidebar:
    st.header("Ağ parametreleri")
    sc = st.selectbox("Test senaryosu", list(SCENARIOS), key="sc",
                      format_func=lambda k: SCENARIOS[k])
    b = BEST[sc]
    st.button("⭐ Bu senaryonun en iyi ağıyla eğit", on_click=load_best, width="stretch",
              help=(f"Ağ {b['network']}: " if b["network"] else "") +
                   f"24-{'-'.join(map(str, b['hidden']))}-4, λ={b['lr']}, α={b['momentum']}, "
                   f"{b['epochs']} epoch değerlerini yükler ve eğitimi başlatır")
    h_txt = st.text_input("Gizli katmanlar (virgülle)", key="h_txt", help="Örn: 48  veya  48,24")
    lr = st.number_input("Öğrenme katsayısı λ", 0.001, 1.0, step=0.01, format="%.3f", key="lr")
    mom = st.slider("Momentum α", 0.0, 0.99, step=0.05, key="mom")
    ep = st.number_input("Epoch", 10, 2000, step=10, key="ep")
    run = st.button("▶ Eğit ve test et", type="primary", width="stretch")

if st.session_state.pop("auto_run", False):
    b = BEST[sc]
    st.toast((f"Ağ {b['network']} yüklendi — " if b["network"] else "En iyi ağ yüklendi — ") +
             f"{SCENARIOS[sc]}: 24-{'-'.join(map(str, b['hidden']))}-4, λ={b['lr']}, "
             f"α={b['momentum']}, {b['epochs']} epoch", icon="⭐")
    run = True

try:
    hidden = tuple(int(v) for v in h_txt.replace(" ", "").split(",") if v)
    if any(h <= 0 for h in hidden):
        raise ValueError
except ValueError:
    st.error("Gizli katmanları pozitif tam sayı olarak, virgülle ayırarak girin. Örn: 48 veya 96,48")
    st.stop()
cfg = MLPConfig(hidden=hidden, lr=lr, momentum=mom, epochs=int(ep))

tab1, tab2, tab3 = st.tabs(["📊 Eğit & Test", "🧠 Ağ Görünümü", "🕹️ Robot Demo"])

if run:
    with st.spinner(f"{SCENARIOS[sc]} çalışıyor… ({cfg.topology()})"):
        res = run_scenario(build_mlp(cfg), sc, X, y, label=cfg.label())
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
        demo_model = build_mlp(cfg).fit(Xtr, ytr)
    st.session_state.update(res=res, cfg=cfg, res_sc=sc, model=demo_model, Xte=Xte, yte=yte)

with tab1:
    if "res" not in st.session_state:
        st.info("Soldan parametreleri seçip **Eğit ve test et**'e basın.")
    else:
        res, c = st.session_state["res"], st.session_state["cfg"]
        st.subheader(f"{SCENARIOS[st.session_state['res_sc']]} — {c.topology()}")
        m1, m2, m3, m4 = st.columns(4)
        acc_txt = f"%{100*res.metrics['accuracy']:.2f}"
        if res.std["accuracy"]:          # katlamalar arası standart sapma (artış değil)
            acc_txt += f" ± {100*res.std['accuracy']:.2f}"
        m1.metric("Doğruluk", acc_txt)
        m2.metric("F1 (macro)", f"%{100*res.metrics['f1_macro']:.2f}")
        m3.metric("Kappa", f"{res.metrics['kappa']:.4f}")
        m4.metric("Süre", f"{res.seconds:.1f} s")
        a, b = st.columns([1.1, 1])
        with a:
            show(P.plot_confusion(res.confusion, "Konfüzyon matrisi (toplam)"))
        with b:
            if len(res.per_run) > 1:
                st.write("**Katlama / ayırma başına doğruluk**")
                st.dataframe(pd.DataFrame({"Doğruluk (%)": np.round(100*np.array(res.per_run), 2)},
                                          index=[f"#{i+1}" for i in range(len(res.per_run))]))
            curve = st.session_state["model"].named_steps["mlp"].loss_curve_
            show(P.plot_loss_curve({c.label(): curve}, "Loss eğrisi (%80 eğitim verisi)"))

with tab2:
    if "model" in st.session_state:
        c = st.session_state["cfg"]
        show(P.plot_network(st.session_state["model"], title=f"{c.topology()} — "
                                 "mavi: pozitif, kırmızı: negatif ağırlık"))
    else:
        show(P.plot_network([24, *cfg.hidden, 4], title=f"Seçili topoloji: {cfg.topology()}"))

with tab3:
    if "model" not in st.session_state:
        st.info("Önce bir model eğitin (Eğit & Test).")
    else:
        mdl, Xte, yte = st.session_state["model"], st.session_state["Xte"], st.session_state["yte"]
        n_te = len(yte)
        if st.session_state.get("sample_i", 0) >= n_te:
            st.session_state["sample_i"] = 0

        def random_sample():
            st.session_state["sample_i"] = int(np.random.randint(n_te))

        st.button("🎲 Rastgele örnek", on_click=random_sample)
        i = st.slider("Test örneği", 0, n_te - 1, key="sample_i")
        proba = mdl.predict_proba(Xte[i:i+1])[0]
        pred = int(proba.argmax())
        a, b = st.columns([1, 1])
        with a:
            show(P.plot_robot(Xte[i], pred, int(yte[i])))
        with b:
            st.write("**Çıkış nöronları (olasılık)**")
            st.bar_chart(pd.DataFrame({"olasılık": proba}, index=CLASSES_TR), sort=False, horizontal=True)
            acc = (mdl.predict(Xte) == yte).mean()
            st.write(f"Bu modelin %20 test kümesindeki doğruluğu: **%{100*acc:.2f}**")
