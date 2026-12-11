"""Aplikasi Streamlit: Prediksi Penyakit Jantung Koroner
Final Project Data Mining dan Visualisasi
Model dilatih langsung dari heart_clean.xlsx saat aplikasi dibuka (tanpa berkas joblib).
Jalankan: streamlit run app.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, brier_score_loss
from statsmodels.stats.contingency_tables import mcnemar

st.set_page_config(page_title="Prediksi Penyakit Jantung", page_icon="🫀", layout="wide")

# =================================================================== WARNA DAN GAYA
UNGU, MERAH, BIRU, HIJAU, KUNING, ABU = "#6C5CE7", "#FF6B6B", "#4D96FF", "#2ECC71", "#FFB84C", "#8395A7"
st.markdown(f"""
<style>
header[data-testid="stHeader"] {{display: none;}}
.block-container {{padding-top: 0.8rem; padding-bottom: 0; max-width: 1400px;}}
[data-testid="stSidebarHeader"] {{display: none;}}
[data-testid="stSidebarUserContent"] {{padding-top: 0.6rem;}}
[data-testid="stSidebar"] {{background: linear-gradient(180deg, #f3f0ff 0%, #ffeef0 100%);}}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{gap: 0.25rem;}}
[data-testid="stSidebar"] label p {{font-size: 0.8rem; font-weight: 600; color: #4b3f99;}}
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] input {{min-height: 2rem; height: 2rem; font-size: 0.85rem;}}
.header {{background: linear-gradient(90deg, {UNGU} 0%, #a55eea 45%, {MERAH} 100%); color: white;
          padding: 0.6rem 1.2rem; border-radius: 14px; margin-bottom: 0.3rem; box-shadow: 0 4px 14px rgba(108,92,231,.25);}}
.header h2 {{margin: 0; font-size: 1.4rem; color: white;}}
.header p {{margin: 0; font-size: 0.82rem; opacity: 0.92;}}
.tile {{border-radius: 12px; padding: 0.45rem 0.6rem; color: white; text-align: center; box-shadow: 0 3px 10px rgba(0,0,0,.08);}}
.tile .t {{font-size: 0.75rem; opacity: 0.95;}}
.tile .v {{font-size: 1.3rem; font-weight: 800; line-height: 1.25;}}
.box {{border-left: 5px solid {UNGU}; background: #f6f4ff; border-radius: 8px; padding: 0.5rem 0.8rem; font-size: 0.86rem; margin-bottom: 0.4rem;}}
.ok {{background: #e9f9f0; border-left-color: {HIJAU};}}
.warn {{background: #fff6e8; border-left-color: {KUNING};}}
.note {{font-size: 0.74rem; color: #777;}}
div[data-testid="stTabs"] button p {{font-size: 0.95rem; font-weight: 700;}}
div[data-testid="stTabs"] button[aria-selected="true"] p {{color: {UNGU};}}
</style>""", unsafe_allow_html=True)


def tile(judul, nilai, warna):
    return f'<div class="tile" style="background:{warna}"><div class="t">{judul}</div><div class="v">{nilai}</div></div>'


def koma(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def tata_letak(fig, tinggi=330, judul=None):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=35 if judul else 10, b=10), title=judul,
                      title_font_size=14, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Source Sans Pro, sans-serif", size=12))
    fig.update_xaxes(gridcolor="#eee"); fig.update_yaxes(gridcolor="#eee")
    return fig


PLOT = dict(width="stretch", config={"displayModeBar": False})

# =================================================================== MODEL
SEMUA = ["age", "trtbps", "chol", "thalachh", "oldpeak", "sex", "cp", "fbs", "restecg_abn", "exng", "slp", "caa", "thall"]
TERPILIH = ["trtbps", "oldpeak", "sex", "cp", "slp", "caa", "thall"]       # hasil eliminasi mundur AIC
LEVEL = {"cp": [0, 1, 2], "slp": [0, 1], "caa": [1, 2, 3], "thall": [1, 3]}  # kategori acuan: cp=3, slp=2, caa=0, thall=2
RF_PARAM = dict(n_estimators=500, max_depth=None, max_features="sqrt", min_samples_leaf=10)  # hasil grid search
NAMA = {"trtbps": "Tekanan darah", "oldpeak": "Oldpeak", "sex": "Laki-laki", "cp_0": "Nyeri: asimtomatik",
        "cp_1": "Nyeri: angina atipikal", "cp_2": "Nyeri: non-angina", "slp_0": "ST menurun", "slp_1": "ST datar",
        "caa_1": "1 pembuluh sumbat", "caa_2": "2 pembuluh sumbat", "caa_3": "3 pembuluh sumbat",
        "thall_1": "Thalium: defek tetap", "thall_3": "Thalium: defek reversibel"}


def buat_dummy(df, variabel):
    X = df[variabel].copy()
    for k in LEVEL:
        if k in variabel:
            for lv in LEVEL[k]:
                X[f"{k}_{lv}"] = (X[k] == lv).astype(float)
            X = X.drop(columns=k)
    return sm.add_constant(X.astype(float), has_constant="add")


@st.cache_resource(show_spinner="Melatih model, mohon tunggu sebentar...")
def latih_model():
    data = pd.read_excel(Path(__file__).parent / "heart_clean.xlsx", sheet_name="data_bersih_kode")
    latih, uji = train_test_split(data, test_size=0.2, stratify=data["penyakit"], random_state=42)
    lr = sm.Logit(latih["penyakit"], buat_dummy(latih, TERPILIH)).fit(disp=0)
    rf = RandomForestClassifier(random_state=42, n_jobs=-1, **RF_PARAM).fit(latih[SEMUA], latih["penyakit"])
    hasil = dict(data=data, latih=latih, uji=uji, lr=lr,
                 p_latih=lr.predict(buat_dummy(latih, TERPILIH)).values,
                 p_lr=lr.predict(buat_dummy(uji, TERPILIH)).values,
                 p_rf=rf.predict_proba(uji[SEMUA])[:, 1])
    hasil["lr_final"] = sm.Logit(data["penyakit"], buat_dummy(data, TERPILIH)).fit(disp=0)
    hasil["rf_final"] = RandomForestClassifier(random_state=42, n_jobs=-1, **RF_PARAM).fit(data[SEMUA], data["penyakit"])
    return hasil


M = latih_model()
data, uji, lr = M["data"], M["uji"], M["lr"]
y_uji = uji["penyakit"].values

# hasil yang memerlukan komputasi lama diambil dari notebook analisis
IMPORTANCE = pd.Series({"thall": 0.0352, "caa": 0.0351, "cp": 0.0281, "oldpeak": 0.0138, "sex": 0.0116, "exng": 0.0091,
                        "thalachh": 0.0073, "age": 0.0057, "restecg_abn": 0.0004, "fbs": 0.0, "trtbps": -0.0005,
                        "chol": -0.0019, "slp": -0.0027})
CV = pd.DataFrame({"Regresi logistik": [0.851, 0.817, 0.862, 0.832, 0.914], "Random forest": [0.826, 0.743, 0.866, 0.791, 0.902]},
                  index=["Akurasi", "Sensitivitas", "Presisi", "F1-score", "AUC"])
CV_SD = pd.DataFrame({"Regresi logistik": [0.080, 0.126, 0.104, 0.094, 0.067], "Random forest": [0.067, 0.136, 0.093, 0.094, 0.065]},
                     index=CV.index)

# =================================================================== SIDEBAR: DATA PASIEN
with st.sidebar:
    st.markdown("#### 🩺 Data pasien")
    a, b = st.columns(2)
    age = a.number_input("Usia", 25, 80, 55)
    sex = b.selectbox("Jenis kelamin", [1, 0], format_func=lambda x: "Laki-laki" if x else "Perempuan")
    cp = st.selectbox("Tipe nyeri dada", [0, 1, 2, 3],
                      format_func={0: "Asimtomatik", 1: "Angina atipikal", 2: "Nyeri non-angina", 3: "Angina tipikal"}.get)
    a, b = st.columns(2)
    trtbps = a.number_input("Tekanan darah", 90, 200, 130)
    chol = b.number_input("Kolesterol", 120, 570, 240)
    thalachh = a.number_input("Denyut maks.", 70, 205, 150)
    oldpeak = b.number_input("Oldpeak", 0.0, 6.5, 0.8, 0.1)
    fbs = a.selectbox("Gula darah >120", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    exng = b.selectbox("Angina olahraga", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    restecg_abn = a.selectbox("EKG istirahat", [0, 1], format_func=lambda x: "Abnormal" if x else "Normal")
    caa = b.selectbox("Pembuluh sumbat", [0, 1, 2, 3])
    slp = a.selectbox("Kemiringan ST", [2, 1, 0], format_func={0: "Menurun", 1: "Datar", 2: "Menaik"}.get)
    thall = b.selectbox("Uji thalium", [2, 1, 3], format_func={1: "Defek tetap", 2: "Normal", 3: "Defek reversibel"}.get)

pasien = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trtbps=trtbps, chol=chol, fbs=fbs, restecg_abn=restecg_abn,
                            thalachh=thalachh, exng=exng, oldpeak=oldpeak, slp=slp, caa=caa, thall=thall)])
Xp = buat_dummy(pasien, TERPILIH)
p_lr = float(M["lr_final"].predict(Xp).iloc[0])
p_rf = float(M["rf_final"].predict_proba(pasien[SEMUA])[0, 1])

# =================================================================== HALAMAN UTAMA
st.markdown('<div class="header"><h2>🫀 Prediksi Penyakit Jantung Koroner</h2>'
            '<p>Regresi logistik biner &amp; random forest · 296 pasien · Final Project Data Mining dan Visualisasi</p></div>',
            unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Prediksi", "📊 Eksplorasi data", "✅ Kesesuaian model", "⚖️ Kinerja & perbandingan"])

# ------------------------------------------------------------------- TAB 1: PREDIKSI
with tab1:
    ambang = st.slider("Ambang klasifikasi: pasien dinyatakan sakit jika peluang ≥ ambang", 0.1, 0.9, 0.5, 0.05)

    def gauge(nilai, judul, warna_utama):
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=nilai * 100, number={"suffix": "%", "font": {"size": 34, "color": warna_utama}},
            title={"text": judul, "font": {"size": 15}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": MERAH if nilai >= ambang else HIJAU},
                   "steps": [{"range": [0, ambang * 100], "color": "#e8f8ef"}, {"range": [ambang * 100, 100], "color": "#ffe9e9"}],
                   "threshold": {"line": {"color": UNGU, "width": 4}, "value": ambang * 100}}))
        fig.update_layout(height=195, margin=dict(l=30, r=30, t=40, b=12), paper_bgcolor="rgba(0,0,0,0)")
        return fig

    c1, c2, c3 = st.columns([1, 1, 1.25])
    for kol, nama, p, w in [(c1, "Regresi logistik", p_lr, BIRU), (c2, "Random forest", p_rf, UNGU)]:
        with kol:
            st.plotly_chart(gauge(p, nama, w), **PLOT)
            sakit = p >= ambang
            st.markdown(tile("Hasil klasifikasi", "⚠️ SAKIT" if sakit else "✅ TIDAK SAKIT", MERAH if sakit else HIJAU),
                        unsafe_allow_html=True)
    with c3:
        kontrib = (M["lr_final"].params * Xp.iloc[0]).drop("const")
        kontrib = kontrib[kontrib != 0].rename(index=NAMA).sort_values()
        fig = go.Figure(go.Bar(x=kontrib.values, y=kontrib.index, orientation="h",
                               marker_color=[MERAH if v > 0 else HIJAU for v in kontrib.values],
                               hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        st.plotly_chart(tata_letak(fig, 275, "Faktor yang mendorong prediksi (β × x, regresi logistik)"), **PLOT)
        st.markdown('<p class="note">Merah menaikkan peluang sakit, hijau menurunkannya. Kategori acuan tidak ditampilkan.</p>',
                    unsafe_allow_html=True)
    st.markdown('<p class="note">Peluang = peluang penyempitan arteri koroner &gt; 50%. Garis ungu pada gauge adalah ambang klasifikasi. '
                'Aplikasi ini adalah alat bantu pembelajaran, bukan alat diagnosis.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------- TAB 2: EKSPLORASI
with tab2:
    n, ps = len(data), data["penyakit"].mean()
    t = st.columns(4)
    for kol, (j, v, w) in zip(t, [("Jumlah pasien", n, UNGU), ("Sakit", f"{int(ps*n)} ({koma(ps*100,1)}%)", MERAH),
                                  ("Tidak sakit", f"{n-int(ps*n)} ({koma(100-ps*100,1)}%)", HIJAU), ("Prediktor", 13, BIRU)]):
        kol.markdown(tile(j, v, w), unsafe_allow_html=True)
    label_var = {"age": "Usia", "thalachh": "Denyut maks.", "oldpeak": "Oldpeak", "trtbps": "Tekanan darah", "chol": "Kolesterol",
                 "cp": "Nyeri dada", "thall": "Thalium", "caa": "Pembuluh sumbat", "sex": "Jenis kelamin", "exng": "Angina olahraga",
                 "slp": "Kemiringan ST", "fbs": "Gula darah", "restecg_abn": "EKG"}
    kode = {"cp": {0: "Asimtomatik", 1: "Atipikal", 2: "Non-angina", 3: "Tipikal"}, "thall": {1: "Defek tetap", 2: "Normal", 3: "Reversibel"},
            "sex": {0: "Perempuan", 1: "Laki-laki"}, "exng": {0: "Tidak", 1: "Ya"}, "slp": {0: "Menurun", 1: "Datar", 2: "Menaik"},
            "caa": {0: "0", 1: "1", 2: "2", 3: "3"}, "fbs": {0: "≤120", 1: ">120"}, "restecg_abn": {0: "Normal", 1: "Abnormal"}}
    v = st.pills("Pilih variabel", list(label_var), format_func=label_var.get, default="cp", key="eks") or "cp"
    c1, c2 = st.columns([1.6, 1])
    label = data["penyakit"].map({0: "Tidak sakit", 1: "Sakit"})
    with c1:
        fig = go.Figure()
        if v in kode:
            tb = pd.crosstab(data[v].map(kode[v]), label, normalize="index") * 100
            for kls, w in [("Sakit", MERAH), ("Tidak sakit", HIJAU)]:
                fig.add_bar(y=tb.index, x=tb[kls], name=kls, orientation="h", marker_color=w,
                            text=tb[kls].round(0).astype(int).astype(str) + "%", textposition="inside")
            fig.update_layout(barmode="stack", xaxis_title="Persentase (%)", legend=dict(orientation="h", y=1.12))
            chi2, p, dbb, _ = stats.chi2_contingency(pd.crosstab(data[v], data["penyakit"]), correction=False)
            uji_teks = f"Uji Chi-square: χ² = {koma(chi2,2)}, db = {dbb}, p-value = {p:.2e}"
        else:
            for kls, w in [("Tidak sakit", HIJAU), ("Sakit", MERAH)]:
                fig.add_box(y=data.loc[label == kls, v], name=kls, marker_color=w, boxmean=True)
            fig.update_layout(showlegend=False, yaxis_title=label_var[v])
            u, p = stats.mannwhitneyu(data.loc[data.penyakit == 0, v], data.loc[data.penyakit == 1, v])
            uji_teks = f"Uji Mann–Whitney: U = {koma(u,1)}, p-value = {p:.2e}"
        st.plotly_chart(tata_letak(fig, 300), **PLOT)
    with c2:
        sig = p < 0.05
        st.markdown(f'<div class="box">{uji_teks}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="box {"ok" if sig else "warn"}"><b>Keputusan:</b> '
                    f'{"Tolak H₀. Variabel ini berhubungan signifikan dengan status penyakit." if sig else "Gagal tolak H₀. Tidak ada hubungan signifikan dengan status penyakit."}'
                    f'</div>', unsafe_allow_html=True)
        if v not in kode:
            ringkas = data.groupby(label)[v].agg(["mean", "std", "median"]).round(2)
            ringkas.columns = ["Rata-rata", "Simp. baku", "Median"]
            st.dataframe(ringkas, width="stretch")

# ------------------------------------------------------------------- TAB 3: KESESUAIAN MODEL (REGRESI LOGISTIK)
with tab3:
    pil = st.pills("Pilih pengujian", ["Uji serentak", "Uji parsial (Wald)", "Odds ratio", "Hosmer–Lemeshow", "Ringkasan"],
                   default="Uji serentak", key="kes") or "Uji serentak"
    G = 2 * (lr.llf - lr.llnull); dbG = int(lr.df_model); pG = stats.chi2.sf(G, dbG); nobs = lr.nobs
    cs = 1 - np.exp((2 / nobs) * (lr.llnull - lr.llf)); nk = cs / (1 - np.exp((2 / nobs) * lr.llnull))
    hl = pd.DataFrame({"y": M["latih"]["penyakit"].values, "p": M["p_latih"]})
    hl["Kelompok"] = pd.qcut(hl["p"].rank(method="first"), 10, labels=range(1, 11))
    th = hl.groupby("Kelompok", observed=True).agg(n=("y", "size"), Observasi=("y", "sum"), Harapan=("p", "sum"))
    th["Kontribusi"] = (th.Observasi - th.Harapan) ** 2 / (th.Harapan * (1 - th.Harapan / th.n))
    HL = th["Kontribusi"].sum(); pHL = stats.chi2.sf(HL, 8)
    tab_par = pd.DataFrame({"B": lr.params, "SE": lr.bse, "Wald": (lr.params / lr.bse) ** 2, "p-value": lr.pvalues,
                            "OR": np.exp(lr.params), "OR bawah": np.exp(lr.conf_int()[0]), "OR atas": np.exp(lr.conf_int()[1])}
                           ).drop("const").rename(index=NAMA)

    if pil == "Uji serentak":
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.markdown('<div class="box"><b>Hipotesis</b><br>H₀: β₁ = β₂ = … = β₁₃ = 0 (tidak ada prediktor yang berpengaruh)<br>'
                        'H₁: minimal ada satu βⱼ ≠ 0<br><b>Statistik uji:</b> G = −2 ln(L₀ / L₁) ~ χ²(db = 13)</div>', unsafe_allow_html=True)
            t = st.columns(3)
            t[0].markdown(tile("G", koma(G), UNGU), unsafe_allow_html=True)
            t[1].markdown(tile("χ²(0,05; 13)", koma(stats.chi2.ppf(.95, dbG)), BIRU), unsafe_allow_html=True)
            t[2].markdown(tile("p-value", f"{pG:.1e}", MERAH), unsafe_allow_html=True)
            st.markdown(f'<div class="box ok" style="margin-top:.5rem"><b>Keputusan:</b> G = {koma(G)} &gt; χ²tabel sehingga H₀ ditolak. '
                        'Minimal ada satu prediktor yang berpengaruh signifikan terhadap penyakit jantung koroner.</div>', unsafe_allow_html=True)
        with c2:
            t = st.columns(3)
            t[0].markdown(tile("R² McFadden", koma(lr.prsquared), UNGU), unsafe_allow_html=True)
            t[1].markdown(tile("R² Cox–Snell", koma(cs), BIRU), unsafe_allow_html=True)
            t[2].markdown(tile("R² Nagelkerke", koma(nk), HIJAU), unsafe_allow_html=True)
            xs = np.linspace(0, max(G * 1.1, 60), 400)
            fig = go.Figure(go.Scatter(x=xs, y=stats.chi2.pdf(xs, dbG), fill="tozeroy", line_color=BIRU, name="χ²(13)"))
            fig.add_vline(x=stats.chi2.ppf(.95, dbG), line_dash="dash", line_color=KUNING, annotation_text="χ² tabel")
            fig.add_vline(x=G, line_color=MERAH, line_width=3, annotation_text=f"G = {koma(G,1)}")
            st.plotly_chart(tata_letak(fig, 250, "Posisi statistik G pada distribusi χ²"), **PLOT)

    elif pil == "Uji parsial (Wald)":
        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.markdown('<div class="box"><b>Hipotesis</b><br>H₀: βⱼ = 0 (prediktor ke-j tidak berpengaruh)<br>H₁: βⱼ ≠ 0<br>'
                        '<b>Statistik uji:</b> W = (β̂ⱼ / SE)² ~ χ²(1)<br>Tolak H₀ jika p-value &lt; 0,05</div>', unsafe_allow_html=True)
            pilih = st.selectbox("Klik untuk melihat satu prediktor", tab_par.index)
            r = tab_par.loc[pilih]; sig = r["p-value"] < .05
            st.markdown(f'<div class="box {"ok" if sig else "warn"}"><b>{pilih}</b><br>B = {koma(r.B)}, SE = {koma(r.SE)}, '
                        f'Wald = {koma(r.Wald)}, p-value = {koma(r["p-value"],4)}<br><b>Keputusan:</b> '
                        f'{"Tolak H₀, berpengaruh signifikan." if sig else "Gagal tolak H₀, tidak signifikan."}</div>', unsafe_allow_html=True)
        with c2:
            s = tab_par.sort_values("Wald")
            fig = go.Figure(go.Bar(x=s["Wald"], y=s.index, orientation="h",
                                   marker_color=[HIJAU if p < .05 else ABU for p in s["p-value"]],
                                   customdata=s["p-value"], hovertemplate="%{y}<br>Wald = %{x:.3f}<br>p = %{customdata:.4f}<extra></extra>"))
            fig.add_vline(x=stats.chi2.ppf(.95, 1), line_dash="dash", line_color=MERAH, annotation_text="χ²(0,05;1) = 3,84")
            st.plotly_chart(tata_letak(fig, 330, "Statistik Wald (hijau = signifikan)"), **PLOT)

    elif pil == "Odds ratio":
        c1, c2 = st.columns([1.5, 1])
        s = tab_par.sort_values("OR")
        with c1:
            fig = go.Figure(go.Scatter(x=s["OR"], y=s.index, mode="markers",
                                       marker=dict(size=12, color=[MERAH if p < .05 else ABU for p in s["p-value"]]),
                                       error_x=dict(type="data", symmetric=False, array=s["OR atas"] - s["OR"], arrayminus=s["OR"] - s["OR bawah"],
                                                    color="#bbb"),
                                       hovertemplate="%{y}<br>OR = %{x:.2f}<extra></extra>"))
            fig.add_vline(x=1, line_dash="dash", line_color=UNGU)
            fig.update_xaxes(type="log", title="Odds ratio (skala log) dan IK 95%")
            st.plotly_chart(tata_letak(fig, 340, "Odds ratio (merah = signifikan)"), **PLOT)
        with c2:
            pilih = st.selectbox("Klik untuk menafsirkan", s.index[::-1])
            r = tab_par.loc[pilih]
            acuan = {"Nyeri": "angina tipikal", "ST": "kemiringan ST menaik", "pembuluh": "tidak ada pembuluh tersumbat",
                     "Thalium": "hasil thalium normal", "Laki-laki": "perempuan"}
            ref = next((v for k, v in acuan.items() if k in pilih), None)
            if ref:
                teks = f"Pasien dengan kategori <b>{pilih}</b> memiliki odds sakit <b>{koma(r.OR,2)} kali</b> dibandingkan pasien dengan {ref}"
            else:
                teks = f"Setiap kenaikan satu satuan <b>{pilih}</b> mengalikan odds sakit sebesar <b>{koma(r.OR,3)}</b>"
            sig = r["p-value"] < .05
            st.markdown(f'<div class="box {"ok" if sig else "warn"}">{teks}, dengan prediktor lain dianggap tetap.<br>'
                        f'IK 95%: {koma(r["OR bawah"],2)} – {koma(r["OR atas"],2)}<br>'
                        f'{"Signifikan karena IK tidak memuat 1." if sig else "Tidak signifikan karena IK memuat 1."}</div>', unsafe_allow_html=True)

    elif pil == "Hosmer–Lemeshow":
        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.markdown('<div class="box"><b>Hipotesis</b><br>H₀: model sesuai (tidak ada perbedaan observasi dan harapan)<br>'
                        'H₁: model tidak sesuai<br><b>Statistik uji:</b> Ĉ ~ χ²(db = g − 2 = 8)</div>', unsafe_allow_html=True)
            t = st.columns(2)
            t[0].markdown(tile("Ĉ Hosmer–Lemeshow", koma(HL), UNGU), unsafe_allow_html=True)
            t[1].markdown(tile("p-value", koma(pHL, 4), MERAH if pHL < .05 else HIJAU), unsafe_allow_html=True)
            persen = th["Kontribusi"].iloc[0] / HL * 100
            st.markdown(f'<div class="box warn" style="margin-top:.5rem">p-value &lt; 0,05 sehingga H₀ ditolak. Namun '
                        f'{koma(persen,0)}% nilai Ĉ berasal dari kelompok 1 yang frekuensi harapannya hanya {koma(th.Harapan.iloc[0],2)}. '
                        'Pendekatan χ² tidak andal jika frekuensi harapan kecil, dan pada kelompok lain observasi mendekati harapan.</div>',
                        unsafe_allow_html=True)
        with c2:
            fig = go.Figure()
            fig.add_bar(x=th.index.astype(str), y=th["Observasi"], name="Observasi sakit", marker_color=MERAH)
            fig.add_bar(x=th.index.astype(str), y=th["Harapan"], name="Harapan model", marker_color=BIRU)
            fig.update_layout(barmode="group", xaxis_title="Kelompok desil peluang", yaxis_title="Jumlah pasien sakit",
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(tata_letak(fig, 330), **PLOT)

    else:  # Ringkasan
        t = st.columns(5)
        for kol, (j, v, w) in zip(t, [("Uji serentak G", koma(G), UNGU), ("R² Nagelkerke", koma(nk), BIRU),
                                      ("Prediktor signifikan", f"{(tab_par['p-value'] < .05).sum()} dari 13", HIJAU),
                                      ("Hosmer–Lemeshow p", koma(pHL, 4), KUNING), ("AIC", koma(lr.aic, 2), MERAH)]):
            kol.markdown(tile(j, v, w), unsafe_allow_html=True)
        st.markdown("")
        tampil = tab_par[["B", "SE", "Wald", "p-value", "OR"]].copy()
        st.dataframe(tampil.style.format("{:.3f}").map(lambda x: f"background-color: #e9f9f0" if x < .05 else "", subset=["p-value"]),
                     height=290, width="stretch")

# ------------------------------------------------------------------- TAB 4: KINERJA DAN PERBANDINGAN
with tab4:
    pil = st.pills("Pilih tampilan", ["Matriks konfusi", "Kurva ROC", "Kepentingan variabel RF", "Validasi silang", "Uji McNemar"],
                   default="Matriks konfusi", key="kin") or "Matriks konfusi"

    def ukuran(y, p, thr):
        pr = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
        aman = lambda a, b: a / b if b else 0
        return pr, dict(TN=tn, FP=fp, FN=fn, TP=tp, Akurasi=(tp + tn) / len(y), Sensitivitas=aman(tp, tp + fn),
                        Spesifisitas=aman(tn, tn + fp), Presisi=aman(tp, tp + fp), F1=aman(2 * tp, 2 * tp + fp + fn))

    if pil == "Matriks konfusi":
        a, b = st.columns([1, 2])
        model = a.radio("Model", ["Regresi logistik", "Random forest"], horizontal=True)
        thr = b.slider("Geser ambang untuk melihat perubahan kinerja", 0.1, 0.9, 0.5, 0.05, key="thr")
        p = M["p_lr"] if model == "Regresi logistik" else M["p_rf"]
        _, u = ukuran(y_uji, p, thr)
        c1, c2 = st.columns([1, 1.3])
        with c1:
            z = [[u["TN"], u["FP"]], [u["FN"], u["TP"]]]
            fig = go.Figure(go.Heatmap(z=z, x=["Prediksi: tidak sakit", "Prediksi: sakit"], y=["Aktual: tidak sakit", "Aktual: sakit"],
                                       colorscale=[[0, "#f3f0ff"], [1, "#a29bfe"]], showscale=False, text=z, texttemplate="%{text}",
                                       textfont=dict(size=26, color="#2d3436")))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(tata_letak(fig, 290, f"{model} · data uji (n = 60)"), **PLOT)
        with c2:
            t = st.columns(3)
            for i, (j, w) in enumerate([("Akurasi", UNGU), ("Sensitivitas", MERAH), ("Spesifisitas", HIJAU),
                                        ("Presisi", BIRU), ("F1", KUNING)]):
                t[i % 3].markdown(tile(j, koma(u[j]), w), unsafe_allow_html=True)
            t[2].markdown(tile("AUC", koma(roc_auc_score(y_uji, p)), ABU), unsafe_allow_html=True)
            st.markdown(f'<div class="box" style="margin-top:.5rem">Dari 28 pasien sakit, <b>{u["TP"]}</b> terdeteksi dan '
                        f'<b>{u["FN"]}</b> terlewat. Dari 32 pasien tidak sakit, <b>{u["TN"]}</b> benar dan <b>{u["FP"]}</b> salah dinyatakan sakit. '
                        'Menurunkan ambang menaikkan sensitivitas tetapi menurunkan spesifisitas.</div>', unsafe_allow_html=True)

    elif pil == "Kurva ROC":
        c1, c2 = st.columns([1.4, 1])
        with c1:
            thr = st.slider("Titik ambang pada kurva", 0.1, 0.9, 0.5, 0.05, key="thr_roc")
            fig = go.Figure()
            for nama, p, w in [("Regresi logistik", M["p_lr"], BIRU), ("Random forest", M["p_rf"], UNGU)]:
                fpr, tpr, _ = roc_curve(y_uji, p)
                fig.add_scatter(x=fpr, y=tpr, name=f"{nama} (AUC {koma(roc_auc_score(y_uji, p))})", line=dict(color=w, width=3))
                _, u = ukuran(y_uji, p, thr)
                fig.add_scatter(x=[1 - u["Spesifisitas"]], y=[u["Sensitivitas"]], mode="markers", marker=dict(size=14, color=w,
                                line=dict(width=2, color="white")), showlegend=False, hovertemplate=f"{nama}<br>ambang {thr}<extra></extra>")
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#bbb"), showlegend=False)
            fig.update_layout(xaxis_title="1 − Spesifisitas", yaxis_title="Sensitivitas", legend=dict(x=.4, y=.1))
            st.plotly_chart(tata_letak(fig, 300), **PLOT)
        with c2:
            st.markdown('<div class="box">Kurva ROC menggambarkan sensitivitas dan 1 − spesifisitas pada semua ambang. Semakin dekat '
                        'kurva ke pojok kiri atas, semakin baik model. AUC = 0,5 berarti setara tebakan acak, sedangkan AUC = 1 '
                        'berarti sempurna.</div>', unsafe_allow_html=True)
            st.markdown('<div class="box ok">AUC kedua model di atas 0,9 sehingga keduanya tergolong sangat baik (excellent) '
                        'dalam membedakan pasien sakit dan tidak sakit.</div>', unsafe_allow_html=True)

    elif pil == "Kepentingan variabel RF":
        c1, c2 = st.columns([1.5, 1])
        with c1:
            s = IMPORTANCE.rename(index={"restecg_abn": "restecg"}).sort_values()
            fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                                   marker=dict(color=s.values, colorscale=[[0, "#dfe6e9"], [0.5, BIRU], [1, UNGU]]),
                                   hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
            st.plotly_chart(tata_letak(fig, 330, "Permutation importance (penurunan AUC)"), **PLOT)
        with c2:
            st.markdown('<div class="box">Permutation importance mengukur seberapa besar AUC turun jika nilai satu variabel diacak. '
                        'Semakin besar penurunannya, semakin penting variabel tersebut.</div>', unsafe_allow_html=True)
            st.markdown('<div class="box ok">Tiga variabel terpenting adalah <b>thall, caa, dan cp</b>. Hasil ini konsisten dengan '
                        'prediktor paling signifikan pada regresi logistik.</div>', unsafe_allow_html=True)
            st.markdown('<p class="note">Nilai diambil dari notebook analisis (50 kali pengacakan pada data uji).</p>', unsafe_allow_html=True)

    elif pil == "Validasi silang":
        c1, c2 = st.columns([1.5, 1])
        with c1:
            fig = go.Figure()
            for nama, w in [("Regresi logistik", BIRU), ("Random forest", UNGU)]:
                fig.add_bar(x=CV.index, y=CV[nama], name=nama, marker_color=w, error_y=dict(type="data", array=CV_SD[nama]),
                            text=[koma(x) for x in CV[nama]], textposition="inside")
            fig.update_layout(barmode="group", yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.12))
            st.plotly_chart(tata_letak(fig, 320), **PLOT)
        with c2:
            st.markdown('<div class="box">Validasi silang 10-fold diulang 5 kali (50 fold) pada data latih. Batang menunjukkan rata-rata '
                        'dan garis menunjukkan simpangan baku antarfold.</div>', unsafe_allow_html=True)
            st.markdown('<div class="box ok">Regresi logistik sedikit lebih unggul pada akurasi, sensitivitas, dan AUC. Uji Wilcoxon '
                        'pada AUC antarfold tidak signifikan (p = 0,061).</div>', unsafe_allow_html=True)
            st.markdown('<p class="note">Nilai diambil dari notebook analisis.</p>', unsafe_allow_html=True)

    else:  # Uji McNemar
        b_lr = (M["p_lr"] >= .5).astype(int) == y_uji; b_rf = (M["p_rf"] >= .5).astype(int) == y_uji
        tb = pd.crosstab(pd.Series(b_lr, name="LR"), pd.Series(b_rf, name="RF")).reindex(index=[True, False], columns=[True, False], fill_value=0)
        pm = mcnemar(tb.values, exact=True).pvalue
        c1, c2 = st.columns([1, 1.2])
        with c1:
            z = tb.values
            fig = go.Figure(go.Heatmap(z=z, x=["RF benar", "RF salah"], y=["LR benar", "LR salah"], showscale=False,
                                       colorscale=[[0, "#fff0f0"], [1, MERAH]], text=z, texttemplate="%{text}", textfont=dict(size=26)))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(tata_letak(fig, 290, "Ketepatan kedua model pada pasien yang sama"), **PLOT)
        with c2:
            st.markdown('<div class="box"><b>Hipotesis</b><br>H₀: proporsi kesalahan regresi logistik dan random forest sama<br>'
                        'H₁: proporsi kesalahan kedua model berbeda<br>Uji hanya memakai sel yang tidak sepakat '
                        f'(LR benar–RF salah = {z[0,1]}, LR salah–RF benar = {z[1,0]}).</div>', unsafe_allow_html=True)
            st.markdown(tile("p-value McNemar (eksak)", koma(pm), HIJAU if pm >= .05 else MERAH), unsafe_allow_html=True)
            st.markdown('<div class="box ok" style="margin-top:.5rem"><b>Keputusan:</b> gagal tolak H₀. Kinerja kedua model tidak '
                        'berbeda signifikan sehingga regresi logistik dapat dipilih karena lebih mudah ditafsirkan.</div>', unsafe_allow_html=True)
