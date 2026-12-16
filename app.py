import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS (DEEP NAVY-TEAL GLASSMORPHISM)
# ==============================================================================
st.set_page_config(
    page_title="Global Aid Intelligence — HELP International",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #06131f 0%, #0a1f2e 45%, #071722 100%);
        color: #e6f1f5;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0b2538 0%, #0f3d4c 52%, #0e5a5c 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 18px;
        padding: 28px 34px;
        margin-bottom: 22px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #34d399;
        margin-bottom: 6px;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0 0 8px 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
        max-width: 820px;
    }

    /* Glassmorphism KPI Cards */
    .glass-card {
        background: rgba(15, 39, 56, 0.62);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(56, 189, 248, 0.45);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #38bdf8;
        margin-top: 6px;
    }

    /* Cluster Status Badges */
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
        border: 1px solid rgba(244, 63, 94, 0.5);
    }
    .badge-mid {
        background: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.5);
    }
    .badge-low {
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.5);
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 39, 56, 0.45);
        padding: 8px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.14);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 18px;
        font-weight: 600;
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0284c7, #0d9488) !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. LOAD DATA & ARTEFAK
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
    "child_mort": "Kematian Anak (per 1.000)",
    "exports": "Ekspor (% GDP)",
    "health": "Belanja Kesehatan (% GDP)",
    "imports": "Impor (% GDP)",
    "income": "Pendapatan per Kapita ($)",
    "inflation": "Inflasi (%)",
    "life_expec": "Angka Harapan Hidup (Thn)",
    "total_fer": "Tingkat Fertilitas",
    "gdpp": "GDP per Kapita ($)",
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

CLUSTER_RECOMMENDATION = {
    "Prioritas Bantuan Tinggi": (
        "Alokasi dana darurat & intervensi langsung: fokus pada layanan kesehatan ibu-anak, "
        "nutrisi, sanitasi dasar, serta subsidi penguatan ekonomi mikro."
    ),
    "Negara Berkembang": (
        "Dukungan pembangunan kapasitas: fokus pada infrastruktur kesehatan, pendidikan, "
        "stabilisasi inflasi, dan pembiayaan ekspor produktif."
    ),
    "Negara Maju": (
        "Tidak memerlukan bantuan finansial langsung: berpotensi menjadi negara donor "
        "atau mitra transfer teknologi dan tenaga medis."
    ),
}


@st.cache_data
def load_datasets():
    df = pd.read_csv("country_clustered.csv")
    model_comp = pd.read_csv("model_comparison.csv")
    cluster_prof = pd.read_csv("cluster_profile.csv")
    pca_var = pd.read_csv("pca_variance.csv")
    return df, model_comp, cluster_prof, pca_var


@st.cache_resource
def load_pipeline():
    return joblib.load("kmeans_pipeline.pkl")


df, model_comp, cluster_prof, pca_var = load_datasets()
pipeline = load_pipeline()

# Normalisasi Min-Max (0-100) untuk Radar Chart agar 9 indikator sebanding
df_norm = df.copy()
for col in FEATURES:
    c_min, c_max = df[col].min(), df[col].max()
    df_norm[col] = (df[col] - c_min) / (c_max - c_min) * 100

world_means = df[FEATURES].mean()
world_means_norm = df_norm[FEATURES].mean()


def predict_new_country(input_dict):
    x_df = pd.DataFrame([input_dict])[pipeline["features"]]
    for col in pipeline["features"]:
        low, high = pipeline["winsor_bounds"][col]
        x_df[col] = x_df[col].clip(lower=low, upper=high)
    x_scaled = pipeline["scaler"].transform(x_df)

    if pipeline["model"] is not None:
        cid = int(pipeline["model"].predict(x_scaled)[0])
    else:
        centroids = pipeline["centroids_scaled"]
        cid = min(
            centroids.keys(),
            key=lambda k: np.linalg.norm(x_scaled[0] - centroids[k]),
        )
    return cid, pipeline["id_to_label"][cid]


# ==============================================================================
# 3. HERO BANNER
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-kicker">HELP International • Socio-Economic Clustering System</div>
        <h1 class="hero-title">🌍 Global Aid Intelligence — Interactive Socio-Economic Atlas</h1>
        <p class="hero-sub">
            Pemetaan prioritas bantuan finansial untuk 167 negara berdasarkan 9 indikator kesehatan dan makroekonomi
            menggunakan Unsupervised Machine Learning & Principal Component Analysis.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 4. NAVIGASI TAB UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🌍 Peta Dunia & Inspektor Negara",
        "🌐 Analisis Seluruh Negara",
        "🏆 Evaluasi & Perbandingan Model",
        "🧪 Simulasi Klasifikasi Negara Baru",
    ]
)

# ==============================================================================
# TAB 1: PETA DUNIA & INSPEKTOR NEGARA (2 OPSI EKSPLORASI SINKRON)
# ==============================================================================
with tab1:
    if "selected_country" not in st.session_state:
        st.session_state.selected_country = "Indonesia" if "Indonesia" in df["country"].values else df["country"].iloc[0]

    col_mode, col_search = st.columns([1.1, 1.5])
    with col_mode:
        explore_mode = st.radio(
            "Mode Eksplorasi Negara:",
            ["🖱️ Klik Langsung di Peta Dunia", "🔍 Ketik / Cari Nama Negara"],
            horizontal=True,
        )

    with col_search:
        country_list = sorted(df["country"].tolist())
        if explore_mode == "🔍 Ketik / Cari Nama Negara":
            chosen = st.selectbox(
                "Cari negara (ketik untuk autocomplete):",
                options=country_list,
                index=country_list.index(st.session_state.selected_country),
            )
            st.session_state.selected_country = chosen
        else:
            st.info(
                "Klik salah satu negara pada peta di bawah untuk membuka profil & rekomendasi bantuan secara real-time."
            )

    # Peta Dunia Plotly Choropleth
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
            "gdpp": ":,.0f",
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
    fig_map.update_geos(
        showcoastlines=True,
        coastlinecolor="rgba(148,163,184,0.35)",
        showland=True,
        landcolor="#0f2738",
        showocean=True,
        oceancolor="#06131f",
        bgcolor="rgba(0,0,0,0)",
        projection_type="natural earth",
    )
    fig_map.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(
            title="Status Klaster",
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="center",
            x=0.5,
        ),
        height=470,
    )

    map_event = st.plotly_chart(
        fig_map,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key="world_choropleth",
    )

    # Tangkap klik negara dari peta jika dalam mode klik peta
    if (
        explore_mode == "🖱️ Klik Langsung di Peta Dunia"
        and map_event
        and map_event.selection
        and map_event.selection.points
    ):
        clicked_custom = map_event.selection.points[0].get("customdata")
        if clicked_custom and clicked_custom[0] in df["country"].values:
            st.session_state.selected_country = clicked_custom[0]

    # Panel Detail Negara Terpilih
    sel_name = st.session_state.selected_country
    row = df[df["country"] == sel_name].iloc[0]
    row_norm = df_norm[df_norm["country"] == sel_name].iloc[0]
    c_label = row["cluster_label"]
    badge_cls = CLUSTER_BADGE_CLASS[c_label]

    st.markdown("---")
    st.markdown(
        f"""
        <div class="glass-card" style="margin-bottom:18px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <div class="kpi-label">Inspektor Negara Terpilih</div>
                    <h2 style="margin:0; color:#ffffff;">{sel_name}</h2>
                </div>
                <span class="badge {badge_cls}">{c_label}</span>
            </div>
            <p style="margin-top:12px; color:#cbd5e1; font-size:0.94rem;">
                <b>Rekomendasi Bantuan:</b> {CLUSTER_RECOMMENDATION[c_label]}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_kpi_grid, col_radar_single = st.columns([1.35, 1])

    with col_kpi_grid:
        st.subheader("Indikator Utama vs Rata-rata Dunia")
        kpi_cols = st.columns(3)
        for idx, feat in enumerate(FEATURES):
            val = row[feat]
            delta = val - world_means[feat]
            # Untuk child_mort, inflation, total_fer -> nilai lebih rendah lebih baik
            inv_color = "inverse" if feat in ["child_mort", "inflation", "total_fer"] else "normal"
            fmt_val = f"${val:,.0f}" if feat in ["gdpp", "income"] else f"{val:,.1f}"
            fmt_delta = f"{delta:+,.0f} vs dunia" if feat in ["gdpp", "income"] else f"{delta:+,.1f} vs dunia"
            with kpi_cols[idx % 3]:
                st.metric(
                    label=FEATURE_LABELS[feat],
                    value=fmt_val,
                    delta=fmt_delta,
                    delta_color=inv_color,
                )

    with col_radar_single:
        st.subheader("Profil Radar (Skala 0–100)")
        cluster_norm_mean = df_norm[df_norm["cluster_label"] == c_label][FEATURES].mean()
        radar_labels = [FEATURE_LABELS[f].split(" (")[0] for f in FEATURES]

        fig_rad = go.Figure()
        fig_rad.add_trace(
            go.Scatterpolar(
                r=[row_norm[f] for f in FEATURES],
                theta=radar_labels,
                fill="toself",
                name=sel_name,
                line=dict(color="#38bdf8", width=2.5),
            )
        )
        fig_rad.add_trace(
            go.Scatterpolar(
                r=[cluster_norm_mean[f] for f in FEATURES],
                theta=radar_labels,
                fill="toself",
                name=f"Rata-rata {c_label}",
                line=dict(color=CLUSTER_COLORS[c_label], width=2, dash="dot"),
            )
        )
        fig_rad.add_trace(
            go.Scatterpolar(
                r=[world_means_norm[f] for f in FEATURES],
                theta=radar_labels,
                name="Rata-rata Dunia",
                line=dict(color="#94a3b8", width=1.8, dash="dash"),
            )
        )
        fig_rad.update_layout(
            polar=dict(
                bgcolor="rgba(15, 39, 56, 0.45)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0", size=11),
            legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
            margin=dict(l=40, r=40, t=25, b=50),
            height=410,
        )
        st.plotly_chart(fig_rad, use_container_width=True)

# ==============================================================================
# TAB 2: ANALISIS SELURUH NEGARA (GLOBAL OVERVIEW & EDA)
# ==============================================================================
with tab2:
    # KPI Global
    high_prio_df = df[df["cluster_label"] == "Prioritas Bantuan Tinggi"]
    best_sil = model_comp.loc[0, "Silhouette_Score"]
    best_algo = model_comp.loc[0, "Model"]

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-label">Total Negara Dianalisis</div>
            <div class="kpi-value">{len(df)}</div>
            <div class="kpi-sub">9 Indikator Sosial-Ekonomi</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-label">Prioritas Bantuan Tinggi</div>
            <div class="kpi-value" style="color:#fb7185;">{len(high_prio_df)} Negara</div>
            <div class="kpi-sub">{len(high_prio_df)/len(df)*100:.1f}% dari total populasi data</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-label">Rata-rata GDPP Prioritas</div>
            <div class="kpi-value">${high_prio_df['gdpp'].mean():,.0f}</div>
            <div class="kpi-sub">Rata-rata dunia: ${df['gdpp'].mean():,.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-label">Silhouette Score Terbaik</div>
            <div class="kpi-value" style="color:#34d399;">{best_sil:.4f}</div>
            <div class="kpi-sub">Model: {best_algo}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Filter Interaktif
    f1, f2, f3 = st.columns([1.2, 1, 1])
    with f1:
        selected_clusters = st.multiselect(
            "Filter Klaster:",
            options=["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"],
            default=["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"],
        )
    with f2:
        gdpp_range = st.slider(
            "Rentang GDP per Kapita ($):",
            min_value=int(df["gdpp"].min()),
            max_value=int(df["gdpp"].max()),
            value=(int(df["gdpp"].min()), int(df["gdpp"].max())),
        )
    with f3:
        cm_range = st.slider(
            "Rentang Kematian Anak:",
            min_value=float(df["child_mort"].min()),
            max_value=float(df["child_mort"].max()),
            value=(float(df["child_mort"].min()), float(df["child_mort"].max())),
        )

    df_filt = df[
        (df["cluster_label"].isin(selected_clusters))
        & (df["gdpp"].between(gdpp_range[0], gdpp_range[1]))
        & (df["child_mort"].between(cm_range[0], cm_range[1]))
    ]

    # Radar Antar Klaster & Interactive Scatter Plot
    c_left, c_right = st.columns([1, 1.35])

    with c_left:
        st.subheader("Perbandingan Profil 3 Klaster")
        fig_radar_all = go.Figure()
        radar_labels = [FEATURE_LABELS[f].split(" (")[0] for f in FEATURES]
        for cl_name in ["Prioritas Bantuan Tinggi", "Negara Berkembang", "Negara Maju"]:
            means_c = df_norm[df_norm["cluster_label"] == cl_name][FEATURES].mean()
            fig_radar_all.add_trace(
                go.Scatterpolar(
                    r=[means_c[f] for f in FEATURES],
                    theta=radar_labels,
                    fill="toself",
                    name=cl_name,
                    line=dict(color=CLUSTER_COLORS[cl_name], width=2.2),
                )
            )
        fig_radar_all.update_layout(
            polar=dict(
                bgcolor="rgba(15, 39, 56, 0.45)",
                radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.2)"),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0", size=11),
            legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
            height=430,
        )
        st.plotly_chart(fig_radar_all, use_container_width=True)

    with c_right:
        st.subheader("Eksplorasi Scatter Plot Interaktif")
        axis_options = FEATURES + ["PC1", "PC2", "PC3"]
        s1, s2, s3 = st.columns(3)
        x_axis = s1.selectbox("Sumbu X:", axis_options, index=axis_options.index("gdpp"))
        y_axis = s2.selectbox("Sumbu Y:", axis_options, index=axis_options.index("child_mort"))
        size_axis = s3.selectbox("Ukuran Bubble:", FEATURES, index=FEATURES.index("income"))

        fig_scat = px.scatter(
            df_filt,
            x=x_axis,
            y=y_axis,
            size=size_axis,
            color="cluster_label",
            hover_name="country",
            color_discrete_map=CLUSTER_COLORS,
            size_max=34,
            opacity=0.85,
        )
        fig_scat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 39, 56, 0.4)",
            font=dict(color="#e2e8f0"),
            legend=dict(title="", orientation="h", y=1.08, x=0.5, xanchor="center"),
            height=360,
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    # Boxplot Distribusi per Klaster
    st.subheader("Distribusi Indikator per Klaster")
    box_feat = st.selectbox(
        "Pilih indikator untuk Boxplot:",
        FEATURES,
        format_func=lambda x: FEATURE_LABELS[x],
    )
    fig_box = px.box(
        df_filt,
        x="cluster_label",
        y=box_feat,
        color="cluster_label",
        points="all",
        hover_name="country",
        color_discrete_map=CLUSTER_COLORS,
        category_orders={
            "cluster_label": [
                "Prioritas Bantuan Tinggi",
                "Negara Berkembang",
                "Negara Maju",
            ]
        },
    )
    fig_box.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 39, 56, 0.4)",
        font=dict(color="#e2e8f0"),
        showlegend=False,
        xaxis_title="",
        yaxis_title=FEATURE_LABELS[box_feat],
        height=380,
    )
    st.plotly_chart(fig_box, use_container_width=True)

    # Tabel Interaktif + Download CSV
    st.subheader(f"Tabel Data Negara ({len(df_filt)} negara ditampilkan)")
    display_cols = ["country", "cluster_label"] + FEATURES
    st.dataframe(df_filt[display_cols], use_container_width=True, hide_index=True)

    csv_bytes = df_filt[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="help_international_filtered_countries.csv",
        mime="text/csv",
    )

# ==============================================================================
# TAB 3: EVALUASI & PERBANDINGAN MODEL
# ==============================================================================
with tab3:
    st.subheader("Perbandingan 3 Algoritma Clustering")
    st.dataframe(model_comp, use_container_width=True, hide_index=True)

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.subheader("Perbandingan Metrik Evaluasi")
        comp_melt = model_comp.melt(
            id_vars="Model",
            value_vars=["Silhouette_Score", "Davies_Bouldin_Index"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_bar = px.bar(
            comp_melt,
            x="Model",
            y="Skor",
            color="Metrik",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#38bdf8", "#f59e0b"],
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 39, 56, 0.4)",
            font=dict(color="#e2e8f0"),
            legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
            height=390,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_m2:
        st.subheader("PCA Explained Variance (Scree Plot)")
        fig_pca = go.Figure()
        fig_pca.add_trace(
            go.Bar(
                x=pca_var["Component"],
                y=pca_var["Explained_Variance_Ratio"] * 100,
                name="Individual Variance (%)",
                marker_color="#0ea5e9",
            )
        )
        fig_pca.add_trace(
            go.Scatter(
                x=pca_var["Component"],
                y=pca_var["Cumulative_Variance"] * 100,
                name="Cumulative Variance (%)",
                mode="lines+markers",
                line=dict(color="#34d399", width=3),
            )
        )
        fig_pca.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 39, 56, 0.4)",
            font=dict(color="#e2e8f0"),
            yaxis_title="Variance Explained (%)",
            legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
            height=390,
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    st.subheader("Rata-rata 9 Indikator per Klaster (Cluster Profiling)")
    st.dataframe(cluster_prof, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: SIMULASI KLASIFIKASI NEGARA BARU
# ==============================================================================
with tab4:
    st.subheader("Simulasi Prediksi Klaster Negara Baru")
    st.write(
        "Gunakan tombol preset di bawah atau geser slider secara manual untuk mensimulasikan "
        "kategori prioritas bantuan bagi profil negara baru."
    )

    PRESETS = {
        "krisis": {
            "child_mort": 115.0,
            "exports": 18.0,
            "health": 4.2,
            "imports": 32.0,
            "income": 1400.0,
            "inflation": 14.5,
            "life_expec": 54.0,
            "total_fer": 5.6,
            "gdpp": 650.0,
        },
        "berkembang": {
            "child_mort": 24.0,
            "exports": 35.0,
            "health": 6.0,
            "imports": 38.0,
            "income": 12500.0,
            "inflation": 5.2,
            "life_expec": 72.5,
            "total_fer": 2.3,
            "gdpp": 6500.0,
        },
        "maju": {
            "child_mort": 4.0,
            "exports": 52.0,
            "health": 10.5,
            "imports": 48.0,
            "income": 46000.0,
            "inflation": 1.6,
            "life_expec": 81.5,
            "total_fer": 1.6,
            "gdpp": 44000.0,
        },
    }

    if "sim_values" not in st.session_state:
        st.session_state.sim_values = PRESETS["berkembang"].copy()

    p1, p2, p3 = st.columns(3)
    if p1.button("🚨 Preset: Profil Negara Krisis", use_container_width=True):
        st.session_state.sim_values = PRESETS["krisis"].copy()
    if p2.button("⚖️ Preset: Profil Negara Berkembang", use_container_width=True):
        st.session_state.sim_values = PRESETS["berkembang"].copy()
    if p3.button("🌟 Preset: Profil Negara Maju", use_container_width=True):
        st.session_state.sim_values = PRESETS["maju"].copy()

    st.markdown("<br>", unsafe_allow_html=True)

    user_input = {}
    s_cols = st.columns(3)
    for idx, feat in enumerate(FEATURES):
        min_v = float(df[feat].min())
        max_v = float(df[feat].max())
        default_v = float(
            np.clip(st.session_state.sim_values[feat], min_v, max_v)
        )
        with s_cols[idx % 3]:
            user_input[feat] = st.slider(
                FEATURE_LABELS[feat],
                min_value=min_v,
                max_value=max_v,
                value=default_v,
                key=f"slider_{feat}_{default_v}",
            )

    pred_id, pred_label = predict_new_country(user_input)
    pred_badge = CLUSTER_BADGE_CLASS[pred_label]

    st.markdown("---")
    st.markdown(
        f"""
        <div class="glass-card" style="text-align:center; padding:26px;">
            <div class="kpi-label">Hasil Prediksi Model ({pipeline['best_model_name']})</div>
            <div style="margin:14px 0;">
                <span class="badge {pred_badge}" style="font-size:1.15rem; padding:10px 22px;">
                    {pred_label}
                </span>
            </div>
            <p style="color:#cbd5e1; max-width:680px; margin:0 auto;">
                {CLUSTER_RECOMMENDATION[pred_label]}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
