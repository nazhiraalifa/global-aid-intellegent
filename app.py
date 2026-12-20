import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. PAGE CONFIG & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="Global Aid Intelligence | Socio-Economic Atlas",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main {
    background-color: #0b1320;
    color: #e2e8f0;
}

.hero-banner {
    background: linear-gradient(135deg, #0a192f 0%, #0d3b4c 52%, #0f766e 100%);
    border: 1px solid rgba(45, 212, 191, 0.25);
    border-radius: 18px;
    padding: 28px 34px;
    margin-bottom: 22px;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.35);
}

.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #ffffff 0%, #5eead4 65%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 1.0rem;
    margin-top: 8px;
    margin-bottom: 0;
}

.glass-card {
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    margin-bottom: 14px;
}

.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 6px;
}

.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.82rem;
    color: #5eead4;
    margin-top: 4px;
}

.badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.03em;
}

.badge-high {
    background: rgba(244, 63, 94, 0.18);
    color: #fb7185;
    border: 1px solid rgba(244, 63, 94, 0.45);
}

.badge-mid {
    background: rgba(245, 158, 11, 0.18);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.45);
}

.badge-low {
    background: rgba(16, 185, 129, 0.18);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.45);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background-color: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 10px 18px;
    color: #cbd5e1;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0d9488, #0284c7) !important;
    color: #ffffff !important;
    border: none !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==============================================================================
# 2. CONSTANTS & DATA LOADER
# ==============================================================================
FEATURES = [
    "child_mort",
    "exports",
    "health",
    "imports",
    "income",
    "inflation",
    "life_expec",
    "total_fer",
    "gdpp",
]

FEATURE_LABELS = {
    "child_mort": "Child Mortality (per 1.000)",
    "exports": "Exports (% GDP)",
    "health": "Health Spending (% GDP)",
    "imports": "Imports (% GDP)",
    "income": "Net Income / Capita (USD)",
    "inflation": "Inflation Rate (%)",
    "life_expec": "Life Expectancy (Years)",
    "total_fer": "Total Fertility Rate",
    "gdpp": "GDP per Capita (USD)",
}

CLUSTER_COLORS = {
    "Prioritas Bantuan Tinggi": "#f43f5e",
    "Negara Berkembang": "#f59e0b",
    "Negara Maju": "#10b981",
}

CLUSTER_BADGE_CLASS = {
    "Prioritas Bantuan Tinggi": "badge-high",
    "Negara Berkembang": "badge-mid",
    "Negara Maju": "badge-low",
}

CLUSTER_RECOMMENDATIONS = {
    "Prioritas Bantuan Tinggi": (
        "Membutuhkan intervensi bantuan finansial segera dari HELP International, "
        "terutama untuk layanan kesehatan ibu-anak, sanitasi dasar, dan penguatan ekonomi mikro."
    ),
    "Negara Berkembang": (
        "Prioritas menengah. Cocok untuk program bantuan teknis, pendidikan, "
        "dan penguatan infrastruktur jangka menengah guna mencegah kerentanan ekonomi."
    ),
    "Negara Maju": (
        "Mandiri secara ekonomi dan kesehatan. Tidak menjadi target dana bantuan darurat; "
        "berpotensi menjadi negara mitra donor."
    ),
}


@st.cache_data
def load_datasets():
    df_c = pd.read_csv("country_clustered.csv")
    df_m = pd.read_csv("model_comparison.csv")
    df_p = pd.read_csv("cluster_profile.csv")
    df_v = pd.read_csv("pca_variance.csv")
    return df_c, df_m, df_p, df_v


@st.cache_resource
def load_pipeline():
    return joblib.load("kmeans_pipeline.pkl")


def normalize_for_radar(df_ref: pd.DataFrame, values_dict: dict) -> list:
    norm_vals = []
    for col in FEATURES:
        cmin = df_ref[col].min()
        cmax = df_ref[col].max()
        val = values_dict[col]
        scaled = (val - cmin) / (cmax - cmin) if cmax > cmin else 0.0
        norm_vals.append(round(float(np.clip(scaled, 0.0, 1.0)) * 100, 2))
    return norm_vals


def predict_new_country(pipeline_obj: dict, input_dict: dict):
    feats = pipeline_obj["features"]
    bounds = pipeline_obj["winsor_bounds"]
    arr = np.array(
        [
            np.clip(input_dict[f], bounds[f][0], bounds[f][1])
            for f in feats
        ],
        dtype=float,
    ).reshape(1, -1)

    arr_scaled = pipeline_obj["scaler"].transform(arr)

    if pipeline_obj.get("model") is not None:
        cid = int(pipeline_obj["model"].predict(arr_scaled)[0])
    else:
        centroids = pipeline_obj["centroids_scaled"]
        cid = min(
            centroids.keys(),
            key=lambda k: float(np.linalg.norm(arr_scaled[0] - centroids[k])),
        )

    label = pipeline_obj["id_to_label"][cid]
    return cid, label


try:
    df, model_comp_df, cluster_profile_df, pca_var_df = load_datasets()
    pipeline = load_pipeline()
except FileNotFoundError as e:
    st.error(
        f"File artefak tidak ditemukan: {e}. Pastikan Anda sudah menjalankan notebook "
        "dan mengunggah seluruh file CSV serta `kmeans_pipeline.pkl` ke folder yang sama dengan `app.py`."
    )
    st.stop()

# Inisialisasi session state untuk negara terpilih
if "selected_country" not in st.session_state:
    default_c = (
        df[df["cluster_label"] == "Prioritas Bantuan Tinggi"]["country"].iloc[0]
        if (df["cluster_label"] == "Prioritas Bantuan Tinggi").any()
        else df["country"].iloc[0]
    )
    st.session_state["selected_country"] = default_c

# ==============================================================================
# 3. HERO BANNER
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">🌍 Global Aid Intelligence — Interactive Socio-Economic Atlas</h1>
        <p class="hero-subtitle">
            Sistem Pendukung Keputusan Berbasis Unsupervised Machine Learning untuk Pemetaan Prioritas
            Bantuan Finansial HELP International (167 Negara &amp; 9 Indikator Sosial-Ekonomi).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
# ==============================================================================
# 3B. GLOBAL KPI CARDS (SELALU TAMPIL DI ATAS TAB)
# ==============================================================================
total_countries = len(df)
priority_df = df[df["cluster_label"] == "Prioritas Bantuan Tinggi"]
n_priority = len(priority_df)
avg_gdpp_priority = priority_df["gdpp"].mean()
best_sil = model_comp_df.iloc[0]["Silhouette_Score"]
best_model_lbl = model_comp_df.iloc[0]["Model"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Total Negara Dianalisis</div>
        <div class="kpi-value">{total_countries}</div><div class="kpi-sub">100% Cakupan Dataset</div></div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Prioritas Bantuan Tinggi</div>
        <div class="kpi-value" style="color:#fb7185;">{n_priority} Negara</div>
        <div class="kpi-sub">{(n_priority/total_countries)*100:.1f}% dari total negara</div></div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Rata-rata GDPP Prioritas</div>
        <div class="kpi-value">${avg_gdpp_priority:,.0f}</div>
        <div class="kpi-sub">USD per kapita / tahun</div></div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="glass-card"><div class="kpi-label">Silhouette Terbaik ({best_model_lbl})</div>
        <div class="kpi-value" style="color:#34d399;">{best_sil:.4f}</div>
        <div class="kpi-sub">Evaluasi Klasterisasi k=3</div></div>""",
        unsafe_allow_html=True,
    )
# ==============================================================================
# 4. NAVIGATION TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🌍 Peta Dunia & Inspektor Negara",
        "🌐 Analisis Seluruh Negara (EDA)",
        "🏆 Evaluasi & Perbandingan Model",
        "🧪 Simulasi Klasifikasi Negara Baru",
    ]
)

# ==============================================================================
# TAB 1: PETA DUNIA & INSPEKTOR NEGARA
# ==============================================================================
with tab1:
    ctrl_col1, ctrl_col2 = st.columns([1.2, 2.0])
    with ctrl_col1:
        explore_mode = st.radio(
            "Mode Eksplorasi Negara:",
            ["Klik Langsung di Peta Dunia", "Ketik / Cari Nama Negara"],
            horizontal=True,
        )
    with ctrl_col2:
        country_list = sorted(df["country"].unique().tolist())
        if explore_mode == "Ketik / Cari Nama Negara":
            chosen_from_box = st.selectbox(
                "Cari & Pilih Negara (167 Negara):",
                options=country_list,
                index=country_list.index(st.session_state["selected_country"]),
            )
            st.session_state["selected_country"] = chosen_from_box
        else:
            st.info(
                "💡 Klik langsung salah satu negara pada peta di bawah untuk membuka inspektor detailnya secara real-time."
            )

    fig_map = px.choropleth(
        df,
        locations="country_map",
        locationmode="country names",
        color="cluster_label",
        hover_name="country",
        custom_data=["country"],
        hover_data={
            "country_map": False,
            "cluster_label": True,
            "gdpp": ":$,.0f",
            "child_mort": ":.1f",
            "life_expec": ":.1f",
        },
        color_discrete_map=CLUSTER_COLORS,
        category_orders={
            "cluster_label": [
                "Prioritas Bantuan Tinggi",
                "Negara Berkembang",
                "Negara Maju",
            ]
        },
    )
    fig_map.update_layout(
        height=490,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor="rgba(148,163,184,0.35)",
            projection_type="natural earth",
            bgcolor="rgba(0,0,0,0)",
            landcolor="#1e293b",
            oceancolor="#0b1320",
            showocean=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            title=None,
            font=dict(color="#e2e8f0", size=12),
            bgcolor="rgba(15,23,42,0.75)",
        ),
    )

    map_event = st.plotly_chart(
        fig_map,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key="world_map_selector",
    )

    # Tangkap klik negara pada peta jika mode klik aktif
    if explore_mode == "Klik Langsung di Peta Dunia" and map_event:
        points = map_event.get("selection", {}).get("points", [])
        if points:
            cd = points[0].get("customdata")
            if cd and len(cd) > 0 and cd[0] in country_list:
                st.session_state["selected_country"] = cd[0]

    # Panel Detail Negara Terpilih
    sel_name = st.session_state["selected_country"]
    row = df[df["country"] == sel_name].iloc[0]
    c_label = row["cluster_label"]
    badge_cls = CLUSTER_BADGE_CLASS[c_label]

    aid_text = ""
    if "aid_allocation_usd" in df.columns and row["aid_allocation_usd"] > 0:
        aid_text = (
            f"<br><span style='color:#5eead4; font-weight:700;'>"
            f"💰 Estimasi Alokasi Dana Top-15: ${row['aid_allocation_usd']:,.0f} USD "
            f"(Vulnerability Index: {row['vulnerability_index']:.1f}/100)</span>"
        )

    st.markdown(
        f"""
        <div class="glass-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <span class="kpi-label">Inspektor Negara Terpilih</span>
                    <h2 style="margin:2px 0 6px 0; color:#f8fafc;">{sel_name}</h2>
                </div>
                <span class="badge {badge_cls}">{c_label}</span>
            </div>
            <p style="color:#cbd5e1; margin:8px 0 0 0; font-size:0.94rem;">
                <b>Rekomendasi Kebijakan:</b> {CLUSTER_RECOMMENDATIONS[c_label]}{aid_text}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    detail_left, detail_right = st.columns([1.35, 1.0])

    with detail_left:
        st.markdown("#### 📊 Profil 9 Indikator vs Rata-Rata Dunia")
        world_means = df[FEATURES].mean()
        grid_cols = st.columns(3)
        for idx, col in enumerate(FEATURES):
            val = float(row[col])
            w_mean = float(world_means[col])
            delta_val = val - w_mean
            # Untuk child_mort, inflation, total_fer: lebih rendah lebih baik
            delta_color = "inverse" if col in ["child_mort", "inflation", "total_fer"] else "normal"
            if col in ["gdpp", "income"]:
                val_str = f"${val:,.0f}"
                delta_str = f"{delta_val:+,.0f} vs dunia"
            else:
                val_str = f"{val:.2f}"
                delta_str = f"{delta_val:+.2f} vs dunia"

            with grid_cols[idx % 3]:
                st.metric(
                    label=FEATURE_LABELS[col],
                    value=val_str,
                    delta=delta_str,
                    delta_color=delta_color,
                )

    with detail_right:
        st.markdown("#### 🕸️ Radar Profil (Skala Normalisasi 0–100)")
        cluster_means = df[df["cluster_label"] == c_label][FEATURES].mean().to_dict()
        world_means_dict = world_means.to_dict()
        country_dict = {f: float(row[f]) for f in FEATURES}

        r_country = normalize_for_radar(df, country_dict)
        r_cluster = normalize_for_radar(df, cluster_means)
        r_world = normalize_for_radar(df, world_means_dict)
        theta_labels = [f.upper() for f in FEATURES]

        fig_radar_single = go.Figure()
        fig_radar_single.add_trace(
            go.Scatterpolar(
                r=r_country + [r_country[0]],
                theta=theta_labels + [theta_labels[0]],
                fill="toself",
                name=sel_name,
                line=dict(color=CLUSTER_COLORS[c_label], width=2.5),
            )
        )
        fig_radar_single.add_trace(
            go.Scatterpolar(
                r=r_cluster + [r_cluster[0]],
                theta=theta_labels + [theta_labels[0]],
                fill="none",
                name=f"Rata-rata {c_label}",
                line=dict(color="#38bdf8", width=2, dash="dash"),
            )
        )
        fig_radar_single.add_trace(
            go.Scatterpolar(
                r=r_world + [r_world[0]],
                theta=theta_labels + [theta_labels[0]],
                fill="none",
                name="Rata-rata Dunia",
                line=dict(color="#94a3b8", width=1.8, dash="dot"),
            )
        )
        fig_radar_single.update_layout(
            height=380,
            margin=dict(l=35, r=35, t=25, b=25),
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(15,23,42,0.5)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            ),
            legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
            font=dict(color="#e2e8f0"),
        )
        st.plotly_chart(fig_radar_single, use_container_width=True)

# ==============================================================================
# TAB 2: ANALISIS SELURUH NEGARA (GLOBAL OVERVIEW & EDA)
# ==============================================================================
with tab2:
    # Filter Interaktif
    st.markdown("#### 🎛️ Filter Global")
    fcol1, fcol2, fcol3 = st.columns([1.4, 1.0, 1.0])
    with fcol1:
        selected_clusters = st.multiselect(
            "Filter Klaster:",
            options=["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"],
            default=["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"],
        )
    with fcol2:
        gdpp_min, gdpp_max = float(df["gdpp"].min()), float(df["gdpp"].max())
        gdpp_range = st.slider("Rentang GDPP (USD):", gdpp_min, gdpp_max, (gdpp_min, gdpp_max))
    with fcol3:
        cm_min, cm_max = float(df["child_mort"].min()), float(df["child_mort"].max())
        cm_range = st.slider("Rentang Child Mortality:", cm_min, cm_max, (cm_min, cm_max))

    df_filtered = df[
        (df["cluster_label"].isin(selected_clusters))
        & (df["gdpp"].between(gdpp_range[0], gdpp_range[1]))
        & (df["child_mort"].between(cm_range[0], cm_range[1]))
    ]

    # Radar Antar-Klaster & Interactive Scatter
    c_eda1, c_eda2 = st.columns([1.0, 1.35])

    with c_eda1:
        st.markdown("#### 🕸️ Perbandingan Profil 3 Klaster")
        fig_radar_all = go.Figure()
        theta_lbl = [f.upper() for f in FEATURES]
        for lbl in ["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"]:
            sub = df[df["cluster_label"] == lbl]
            if not sub.empty:
                vals = normalize_for_radar(df, sub[FEATURES].mean().to_dict())
                fig_radar_all.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=theta_lbl + [theta_lbl[0]],
                        fill="toself",
                        name=lbl,
                        line=dict(color=CLUSTER_COLORS[lbl], width=2),
                        opacity=0.65,
                    )
                )
        fig_radar_all.update_layout(
            height=430,
            margin=dict(l=35, r=35, t=25, b=25),
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(15,23,42,0.5)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            ),
            legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
            font=dict(color="#e2e8f0"),
        )
        st.plotly_chart(fig_radar_all, use_container_width=True)

    with c_eda2:
        st.markdown("#### ✨ Interactive Scatter Plot")
        axis_options = FEATURES + ["PC1", "PC2"]
        sc1, sc2, sc3 = st.columns(3)
        x_axis = sc1.selectbox("Sumbu X:", axis_options, index=axis_options.index("gdpp"))
        y_axis = sc2.selectbox("Sumbu Y:", axis_options, index=axis_options.index("child_mort"))
        size_axis = sc3.selectbox("Ukuran Bubble:", FEATURES, index=FEATURES.index("income"))

        fig_scatter = px.scatter(
            df_filtered,
            x=x_axis,
            y=y_axis,
            size=df_filtered[size_axis].clip(lower=0.1),
            color="cluster_label",
            hover_name="country",
            color_discrete_map=CLUSTER_COLORS,
            opacity=0.85,
        )
        fig_scatter.update_layout(
            height=360,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.5)",
            font=dict(color="#e2e8f0"),
            legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center", title=None),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Boxplot Distribusi
    st.markdown("#### 📦 Distribusi Indikator per Klaster (Boxplot)")
    box_feat = st.selectbox(
        "Pilih Indikator untuk Boxplot:",
        options=FEATURES,
        format_func=lambda x: FEATURE_LABELS[x],
    )
    fig_box = px.box(
        df_filtered,
        x="cluster_label",
        y=box_feat,
        color="cluster_label",
        points="all",
        hover_name="country",
        color_discrete_map=CLUSTER_COLORS,
        category_orders={
            "cluster_label": ["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"]
        },
    )
    fig_box.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.5)",
        font=dict(color="#e2e8f0"),
        showlegend=False,
        xaxis_title="",
        yaxis_title=FEATURE_LABELS[box_feat],
    )
    st.plotly_chart(fig_box, use_container_width=True)

    # PCA 3D Interactive Scatter Plot
    st.markdown("#### 🧊 Visualisasi Klaster 3D (PCA: PC1, PC2, PC3)")
    fig_pca_3d = px.scatter_3d(
        df_filtered,
        x="PC1",
        y="PC2",
        z="PC3",
        color="cluster_label",
        hover_name="country",
        hover_data={"gdpp": ":$,.0f", "child_mort": ":.1f", "income": ":$,.0f"},
        color_discrete_map=CLUSTER_COLORS,
        opacity=0.85,
    )
    fig_pca_3d.update_traces(marker=dict(size=5))
    fig_pca_3d.update_layout(
        height=520,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        scene=dict(
            xaxis=dict(backgroundcolor="rgba(15,23,42,0.5)", gridcolor="rgba(148,163,184,0.2)"),
            yaxis=dict(backgroundcolor="rgba(15,23,42,0.5)", gridcolor="rgba(148,163,184,0.2)"),
            zaxis=dict(backgroundcolor="rgba(15,23,42,0.5)", gridcolor="rgba(148,163,184,0.2)"),
        ),
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", title=None),
    )
    st.plotly_chart(fig_pca_3d, use_container_width=True)
    
    # Tabel Interaktif + Download CSV
    st.markdown(f"#### 📋 Tabel Data Negara ({len(df_filtered)} Negara Ditampilkan)")
    display_cols = ["country", "cluster_label"] + FEATURES
    if "aid_allocation_usd" in df_filtered.columns:
        display_cols += ["vulnerability_index", "aid_allocation_usd"]

    st.dataframe(df_filtered[display_cols], use_container_width=True, height=340)
    csv_bytes = df_filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="country_clustered_filtered.csv",
        mime="text/csv",
    )

# ==============================================================================
# TAB 3: EVALUASI & PERBANDINGAN MODEL
# ==============================================================================
with tab3:
    st.markdown("#### 🏆 Perbandingan Performa Algoritma Clustering (k = 3)")
    st.dataframe(model_comp_df, use_container_width=True, hide_index=True)

    st.markdown("#### 📊 Perbandingan 3 Metrik Evaluasi")
    metrics_cfg = [
        {
            "col": "Silhouette_Score",
            "title": "Silhouette Score",
            "note": "↑ Makin tinggi makin baik",
            "fmt": ".3f",
            "color": "#14b8a6",
        },
        {
            "col": "Davies_Bouldin_Index",
            "title": "Davies-Bouldin Index",
            "note": "↓ Makin rendah makin baik",
            "fmt": ".3f",
            "color": "#f59e0b",
        },
        {
            "col": "Calinski_Harabasz_Index",
            "title": "Calinski-Harabasz Index",
            "note": "↑ Makin tinggi makin baik",
            "fmt": ".2f",
            "color": "#0ea5e9",
        },
    ]

    m_cols = st.columns(3)
    for col_ui, cfg in zip(m_cols, metrics_cfg):
        with col_ui:
            fig_m = px.bar(
                model_comp_df,
                x="Model",
                y=cfg["col"],
                text_auto=cfg["fmt"],
                color_discrete_sequence=[cfg["color"]],
            )
            fig_m.update_traces(textposition="outside")
            fig_m.update_layout(
                title=dict(
                    text=f"{cfg['title']}<br><sup style='color:#94a3b8'>{cfg['note']}</sup>",
                    x=0.5,
                    xanchor="center",
                    font=dict(size=15, color="#f8fafc"),
                ),
                height=350,
                margin=dict(l=15, r=15, t=65, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.5)",
                font=dict(color="#e2e8f0"),
                showlegend=False,
                xaxis_title="",
                yaxis_title="",
            )
            min_val = float(model_comp_df[cfg["col"]].min())
            max_val = float(model_comp_df[cfg["col"]].max())
            fig_m.update_yaxes(range=[min(0.0, min_val * 1.15), max_val * 1.18])
            st.plotly_chart(fig_m, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📉 PCA Explained Variance (Scree Plot)")
    fig_pca = go.Figure()
    fig_pca.add_trace(
        go.Bar(
            x=pca_var_df["Component"],
            y=pca_var_df["Explained_Variance_Ratio"] * 100,
            name="Individual Variance (%)",
            marker_color="#0ea5e9",
        )
    )
    fig_pca.add_trace(
        go.Scatter(
            x=pca_var_df["Component"],
            y=pca_var_df["Cumulative_Variance"] * 100,
            name="Cumulative Variance (%)",
            mode="lines+markers",
            line=dict(color="#34d399", width=3),
        )
    )
    fig_pca.update_layout(
        height=380,
        yaxis_title="Explained Variance (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.5)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )
    st.plotly_chart(fig_pca, use_container_width=True)

# ==============================================================================
# TAB 4: SIMULASI KLASIFIKASI NEGARA BARU
# ==============================================================================
with tab4:
    st.markdown("#### 🧪 Simulator Prediksi Klaster Negara Baru")
    st.write(
        "Ubah 9 indikator di bawah atau gunakan tombol preset untuk mensimulasikan profil negara baru secara real-time."
    )

    PRESETS = {
        "krisis": {
            "child_mort": 115.0,
            "exports": 22.0,
            "health": 5.2,
            "imports": 38.0,
            "income": 1450.0,
            "inflation": 14.5,
            "life_expec": 56.0,
            "total_fer": 5.4,
            "gdpp": 680.0,
        },
        "berkembang": {
            "child_mort": 24.0,
            "exports": 38.0,
            "health": 6.4,
            "imports": 42.0,
            "income": 11500.0,
            "inflation": 6.2,
            "life_expec": 72.5,
            "total_fer": 2.3,
            "gdpp": 6200.0,
        },
        "maju": {
            "child_mort": 4.2,
            "exports": 52.0,
            "health": 10.5,
            "imports": 48.0,
            "income": 46000.0,
            "inflation": 1.8,
            "life_expec": 81.5,
            "total_fer": 1.6,
            "gdpp": 44000.0,
        },
    }

    # 1. Inisialisasi key tiap slider langsung di session_state
    for col in FEATURES:
        slider_key = f"slider_{col}"
        if slider_key not in st.session_state:
            min_v, max_v = float(df[col].min()), float(df[col].max())
            st.session_state[slider_key] = float(
                np.clip(PRESETS["berkembang"][col], min_v, max_v)
            )

    # 2. Callback untuk menimpa nilai slider saat tombol preset diklik
    def apply_preset(preset_name: str):
        for col in FEATURES:
            min_v, max_v = float(df[col].min()), float(df[col].max())
            st.session_state[f"slider_{col}"] = float(
                np.clip(PRESETS[preset_name][col], min_v, max_v)
            )

    p1, p2, p3 = st.columns(3)
    p1.button(
        "🚨 Profil Negara Krisis",
        use_container_width=True,
        on_click=apply_preset,
        args=("krisis",),
    )
    p2.button(
        "⚖️ Profil Negara Berkembang",
        use_container_width=True,
        on_click=apply_preset,
        args=("berkembang",),
    )
    p3.button(
        "🌟 Profil Negara Maju",
        use_container_width=True,
        on_click=apply_preset,
        args=("maju",),
    )

    st.markdown("---")
    sim_inputs = {}
    s_cols = st.columns(3)
    for idx, col in enumerate(FEATURES):
        min_v = float(df[col].min())
        max_v = float(df[col].max())
        with s_cols[idx % 3]:
            # 3. Hapus parameter value= karena nilainya sudah dikontrol via key
            sim_inputs[col] = st.slider(
                FEATURE_LABELS[col],
                min_value=min_v,
                max_value=max_v,
                key=f"slider_{col}",
            )

    pred_id, pred_label = predict_new_country(pipeline, sim_inputs)
    pred_badge = CLUSTER_BADGE_CLASS[pred_label]

    st.markdown(
        f"""
        <div class="glass-card" style="margin-top:16px; border-left: 5px solid {CLUSTER_COLORS[pred_label]};">
            <div class="kpi-label">Hasil Prediksi Real-Time ({pipeline['best_model_name']})</div>
            <div style="margin:8px 0;">
                <span class="badge {pred_badge}" style="font-size:1.05rem; padding:8px 18px;">{pred_label}</span>
            </div>
            <p style="color:#cbd5e1; margin:8px 0 0 0;">
                <b>Rekomendasi:</b> {CLUSTER_RECOMMENDATIONS[pred_label]}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
