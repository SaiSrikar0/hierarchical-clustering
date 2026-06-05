import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
 
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hierarchical Clustering — Mall Customers",
    page_icon="🌿",
    layout="wide"
)
 
# ── Load artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    hc        = joblib.load("hc_model.pkl")
    meta      = joblib.load("hc_cluster_meta.pkl")
    X_train   = np.load("hc_X_train.npy")
    lbl_train = np.load("hc_labels_train.npy")
    return hc, meta, X_train, lbl_train
 
@st.cache_resource
def compute_linkage(X):
    return linkage(X, method='ward')
 
hc, meta, X_train, lbl_train = load_model()
COLORS    = meta["colors"]
K         = meta["k"]
CENTERS   = meta["centers"]
NEW_COLOR = "#FF00FF"
Z         = compute_linkage(X_train)   # linkage matrix for dendrogram
 
# ── Segment names ─────────────────────────────────────────────────────────────
def segment_name(income, spending):
    if income > 60 and spending < 45:
        return "💰 High Income, Low Spender"
    elif income > 60 and spending >= 45:
        return "🎯 High Income, High Spender"
    elif 40 <= income <= 75 and 40 <= spending <= 65:
        return "📊 Mid Income, Mid Spender"
    elif income < 50 and spending >= 55:
        return "💸 Low Income, High Spender"
    else:
        return "🏦 Low Income, Low Spender"
 
SEG_NAMES = [segment_name(cx, cy) for cx, cy in CENTERS]
 
def predict_cluster(income, spending):
    pt   = np.array([[income, spending]])
    dist = cdist(pt, CENTERS, metric="euclidean")[0]
    return int(np.argmin(dist))
 
# ── Scatter plot ──────────────────────────────────────────────────────────────
def make_scatter(new_income=None, new_spending=None, pred_cluster=None):
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#1A1D24")
 
    for i in range(K):
        mask = lbl_train == i
        ax.scatter(X_train[mask, 0], X_train[mask, 1],
                   s=65, color=COLORS[i], alpha=0.75,
                   edgecolors="white", linewidths=0.4, label=f"Cluster {i}")
 
    ax.scatter(CENTERS[:, 0], CENTERS[:, 1],
               s=220, c="white", marker="X", zorder=5,
               edgecolors="black", linewidths=0.8, label="Centroids")
 
    if new_income is not None:
        ax.scatter(new_income, new_spending,
                   s=380, color=NEW_COLOR, marker="*", zorder=10,
                   edgecolors="white", linewidths=1.2,
                   label=f"New Customer → Cluster {pred_cluster}")
        cx, cy = CENTERS[pred_cluster]
        ax.plot([new_income, cx], [new_spending, cy],
                "--", color=NEW_COLOR, linewidth=1.5, alpha=0.6)
 
    ax.set_xlabel("Annual Income (k$)", color="white", fontsize=12)
    ax.set_ylabel("Spending Score (1-100)", color="white", fontsize=12)
    ax.set_title("Mall Customer Segments — Hierarchical Clustering (K=5)",
                 color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.grid(True, alpha=0.15, color="white")
    ax.legend(loc="upper left", facecolor="#1A1D24", edgecolor="#555",
              labelcolor="white", fontsize=9)
    plt.tight_layout()
    return fig
 
# ── Dendrogram plot ───────────────────────────────────────────────────────────
def make_dendrogram(pred_cluster=None):
    # Map cluster IDs from fcluster (1-indexed) to our 0-indexed colours
    fc = fcluster(Z, K, criterion='maxclust')          # 1..K labels
    # Build a leaf colour map: leaf → hex colour
    n = len(X_train)
    leaf_colors = {}
    for idx in range(n):
        cl = fc[idx] - 1          # 0-indexed
        leaf_colors[idx] = COLORS[cl]
 
    def link_color_func(k):
        return "#888888"
 
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#1A1D24")
 
    ddata = dendrogram(
        Z,
        truncate_mode='lastp',
        p=50,
        leaf_rotation=90,
        leaf_font_size=7,
        show_contracted=True,
        link_color_func=link_color_func,
        ax=ax,
        above_threshold_color="#AAAAAA"
    )
 
    # Draw the cut line — height where 5 clusters emerge
    # Find the threshold: the distance at the (K-1)-th last merge
    cut_height = (Z[-(K-1), 2] + Z[-K, 2]) / 2
    ax.axhline(y=cut_height, color=NEW_COLOR, linestyle='--',
               linewidth=2, label=f'Cut → {K} clusters')
 
    # Colour leaf labels by cluster
    xlbls = ax.get_xmajorticklabels()
    for lbl in xlbls:
        try:
            idx = int(lbl.get_text())
            lbl.set_color(COLORS[fc[idx] - 1])
        except (ValueError, IndexError):
            lbl.set_color("#AAAAAA")
 
    ax.set_title("Dendrogram — Ward Linkage (truncated to 50 leaves)",
                 color="white", fontsize=13, pad=12)
    ax.set_xlabel("Sample Index / Cluster Size", color="white", fontsize=11)
    ax.set_ylabel("Euclidean Distance (Ward)", color="white", fontsize=11)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.grid(True, alpha=0.1, color="white", axis='y')
 
    # Cluster colour legend
    handles = [plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=COLORS[i], markersize=9, label=f'Cluster {i} — {SEG_NAMES[i]}')
               for i in range(K)]
    handles.append(plt.Line2D([0], [0], color=NEW_COLOR, linestyle='--',
                               linewidth=2, label=f'Cut line → {K} clusters'))
    ax.legend(handles=handles, loc="upper right",
              facecolor="#1A1D24", edgecolor="#555",
              labelcolor="white", fontsize=8)
 
    plt.tight_layout()
    return fig, cut_height
 
# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center;color:#F0F0F0;'>🌿 Mall Customer Segmentation</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center;color:#AAA;margin-top:-10px;'>"
    "Hierarchical Clustering (Ward Linkage) — K=5 &nbsp;|&nbsp; "
    "Features: Annual Income & Spending Score &nbsp;|&nbsp; "
    "Prediction via Nearest Centroid</p>",
    unsafe_allow_html=True
)
st.markdown("---")
 
# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔵 Cluster Map & Predict", "🌳 Dendrogram (Tree Structure)"])
 
# ════════════════════════════════ TAB 1 ══════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 2.5], gap="large")
 
    with col_left:
        st.markdown("### 🔍 Predict a New Customer")
        income   = st.slider("Annual Income (k$)",     min_value=0, max_value=150, value=60, step=1)
        spending = st.slider("Spending Score (1-100)", min_value=0, max_value=100, value=50, step=1)
        predict_btn = st.button("🚀 Predict Cluster", use_container_width=True, type="primary")
 
        st.markdown("---")
        st.markdown("### 🗺️ Segment Legend")
        for i in range(K):
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0;'>"
                f"<div style='width:14px;height:14px;border-radius:50%;background:{COLORS[i]};'></div>"
                f"<span style='color:#DDD;font-size:13px;'>Cluster {i} — {SEG_NAMES[i]}</span>"
                f"</div>", unsafe_allow_html=True
            )
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;margin:8px 0;'>"
            f"<div style='width:14px;height:14px;border-radius:50%;background:{NEW_COLOR};'></div>"
            f"<span style='color:#DDD;font-size:13px;'><b>★ New Customer</b></span>"
            f"</div>", unsafe_allow_html=True
        )
 
    with col_right:
        if predict_btn:
            pred  = predict_cluster(income, spending)
            pt    = np.array([[income, spending]])
            dists = cdist(pt, CENTERS, metric="euclidean")[0]
            dist_to_centroid = dists[pred]
 
            st.markdown(
                f"""
                <div style='background:linear-gradient(135deg,#1f1f2e,#2a2a40);
                            border:1.5px solid {COLORS[pred]};border-radius:12px;
                            padding:18px 22px;margin-bottom:18px;'>
                    <h3 style='color:{COLORS[pred]};margin:0 0 6px 0;'>
                        🎯 Predicted: Cluster {pred}</h3>
                    <p style='color:#EEE;margin:0;font-size:15px;'>{SEG_NAMES[pred]}</p>
                    <p style='color:#AAA;margin:6px 0 0 0;font-size:13px;'>
                        Income: <b style='color:#FFF'>{income}k</b> &nbsp;|&nbsp;
                        Spending Score: <b style='color:#FFF'>{spending}</b> &nbsp;|&nbsp;
                        Distance to centroid: <b style='color:#FFF'>{dist_to_centroid:.1f}</b>
                    </p>
                </div>""",
                unsafe_allow_html=True
            )
            st.pyplot(make_scatter(income, spending, pred), use_container_width=True)
        else:
            st.pyplot(make_scatter(), use_container_width=True)
            st.info("👈 Adjust sliders and hit **Predict Cluster** to place a new customer on the map.")
 
# ════════════════════════════════ TAB 2 ══════════════════════════════════════
with tab2:
    st.markdown("### 🌳 Dendrogram — How the Tree Was Built")
    st.markdown(
        "<p style='color:#AAA;font-size:13px;'>"
        "Each leaf = one customer. The tree merges the two closest groups bottom-up "
        "(Ward linkage minimises within-cluster variance at every merge). "
        "The <b style='color:#FF00FF;'>dashed magenta line</b> is the cut that gives 5 clusters — "
        "leaves are coloured by their final cluster assignment.</p>",
        unsafe_allow_html=True
    )
 
    fig_dend, cut_h = make_dendrogram()
    st.pyplot(fig_dend, use_container_width=True)
 
    st.markdown("---")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Samples", len(X_train))
    col_b.metric("Total Merges", len(X_train) - 1)
    col_c.metric(f"Cut Height (→ {K} clusters)", f"{cut_h:.1f}")
 
    st.markdown(
        "<p style='color:#666;font-size:11px;margin-top:8px;'>"
        "ℹ️ Dendrogram is truncated to the last 50 merge nodes for readability. "
        "Numbers in parentheses show how many original samples each contracted node contains.</p>",
        unsafe_allow_html=True
    )