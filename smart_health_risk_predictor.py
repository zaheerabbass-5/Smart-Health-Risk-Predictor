"""
Smart Health Risk Predictor
AI-Based Diabetes & Heart Disease Prediction System
White Theme - Full Screen Layout
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Health Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — WHITE THEME, FULL SCREEN FIT
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Poppins:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp {
    font-family: 'Poppins', sans-serif !important;
    background-color: #f0f4f8 !important;
    color: #1e293b !important;
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding: 0.8rem 1.2rem 0.5rem 1.2rem !important;
    max-width: 100% !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1e40af 0%, #1d4ed8 60%, #2563eb 100%) !important;
    border-right: none !important;
    min-width: 260px !important;
    max-width: 260px !important;
}
[data-testid="stSidebar"] * { color: #e0eaff !important; }
[data-testid="stSidebar"] label { color: #bfdbfe !important; font-size: 0.82rem !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(255,255,255,0.15) !important;
    border-color: rgba(255,255,255,0.25) !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] input {
    background: rgba(255,255,255,0.15) !important;
    border-color: rgba(255,255,255,0.3) !important;
    border-radius: 8px !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: white;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    margin-bottom: 0.8rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important;
    padding: 6px 20px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: #64748b !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    background: #1d4ed8 !important;
    color: white !important;
}

.card {
    background: white;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    box-shadow: 0 2px 12px rgba(30,64,175,0.08);
    border: 1px solid #e2e8f0;
    margin-bottom: 0.8rem;
}
.card-title {
    font-family: 'Nunito', sans-serif;
    font-size: 0.95rem;
    font-weight: 800;
    color: #1e40af;
    margin-bottom: 0.8rem;
    border-bottom: 2px solid #eff6ff;
    padding-bottom: 0.5rem;
}

.stSlider label { font-size: 0.82rem !important; color: #475569 !important; font-weight: 500 !important; }
.stSelectbox label { font-size: 0.82rem !important; color: #475569 !important; font-weight: 500 !important; }
[data-baseweb="select"] > div {
    border-radius: 10px !important;
    border-color: #cbd5e1 !important;
    background: #f8fafc !important;
}

.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.5rem !important;
    font-family: 'Nunito', sans-serif !important;
    font-weight: 800 !important;
    font-size: 0.95rem !important;
    width: 100% !important;
    box-shadow: 0 4px 14px rgba(29,78,216,0.35) !important;
    letter-spacing: 0.02em !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(29,78,216,0.45) !important;
}

.risk-low {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 2px solid #22c55e;
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    margin-bottom: 0.8rem;
}
.risk-medium {
    background: linear-gradient(135deg, #fffbeb, #fef3c7);
    border: 2px solid #f59e0b;
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    margin-bottom: 0.8rem;
}
.risk-high {
    background: linear-gradient(135deg, #fff1f2, #fee2e2);
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    margin-bottom: 0.8rem;
}

.suggestion-box {
    background: #f0f7ff;
    border-left: 4px solid #1d4ed8;
    border-radius: 0 10px 10px 0;
    padding: 0.5rem 1rem;
    margin: 0.3rem 0;
    color: #1e3a8a;
    font-size: 0.82rem;
    font-weight: 500;
}

[data-testid="metric-container"] {
    background: white !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 0.6rem 0.8rem !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05) !important;
}

.header-bar {
    background: linear-gradient(90deg, #1e40af, #2563eb);
    border-radius: 14px;
    padding: 0.8rem 1.5rem;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 4px 16px rgba(29,78,216,0.2);
}

.disclaimer {
    background: #fff7ed;
    border: 1px solid #fed7aa;
    border-radius: 10px;
    padding: 0.7rem 1rem;
    font-size: 0.78rem;
    color: #9a3412;
    margin-top: 0.8rem;
}

.element-container { margin-bottom: 0.3rem !important; }
div[data-testid="column"] { padding: 0 0.4rem !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TRAIN MODELS
# ─────────────────────────────────────────────
@st.cache_resource
def train_models():
    np.random.seed(42)
    n = 1200

    # Diabetes model
    glucose = np.random.normal(120, 30, n).clip(50, 250)
    bmi     = np.random.normal(28, 6, n).clip(15, 50)
    age     = np.random.normal(45, 15, n).clip(18, 90)
    bp      = np.random.normal(80, 12, n).clip(40, 130)
    insulin = np.random.normal(100, 50, n).clip(10, 300)
    rs_d = ((glucose - 70) / 180 * 0.35 + (bmi - 15) / 35 * 0.25 +
            (age - 18) / 72 * 0.20 + (bp - 40) / 90 * 0.10 +
            (insulin - 10) / 290 * 0.10 + np.random.normal(0, 0.05, n))
    y_d  = (rs_d > 0.45).astype(int)
    Xd   = np.column_stack([glucose, bmi, age, bp, insulin])
    sc_d = StandardScaler()
    md   = RandomForestClassifier(n_estimators=100, random_state=42)
    md.fit(sc_d.fit_transform(Xd), y_d)

    # Heart Disease model
    chol  = np.random.normal(210, 45, n).clip(100, 400)
    hr    = np.random.normal(75, 15, n).clip(40, 150)
    age_h = np.random.normal(55, 12, n).clip(18, 90)
    bp_h  = np.random.normal(130, 20, n).clip(80, 220)
    chest = np.random.randint(0, 4, n)
    rs_h = ((chol - 100) / 300 * 0.30 + (age_h - 18) / 72 * 0.25 +
            (bp_h - 80) / 140 * 0.20 + (hr - 40) / 110 * 0.10 +
            chest / 3 * 0.15 + np.random.normal(0, 0.05, n))
    y_h  = (rs_h > 0.42).astype(int)
    Xh   = np.column_stack([chol, age_h, bp_h, hr, chest])
    sc_h = StandardScaler()
    mh   = RandomForestClassifier(n_estimators=100, random_state=42)
    mh.fit(sc_h.fit_transform(Xh), y_h)

    return md, sc_d, mh, sc_h

model_d, scaler_d, model_h, scaler_h = train_models()


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def predict_diabetes(glucose, bmi, age, bp, insulin):
    X = scaler_d.transform([[glucose, bmi, age, bp, insulin]])
    return round(float(model_d.predict_proba(X)[0][1]) * 100, 1)

def predict_heart(chol, age, bp, hr, chest):
    X = scaler_h.transform([[chol, age, bp, hr, chest]])
    return round(float(model_h.predict_proba(X)[0][1]) * 100, 1)

def get_risk(pct):
    if pct < 30:    return "Low",    "🟢", "risk-low",    "#16a34a"
    elif pct <= 60: return "Medium", "🟡", "risk-medium", "#d97706"
    else:           return "High",   "🔴", "risk-high",   "#dc2626"

def bmi_calc(w, h):
    return round(w / (h / 100) ** 2, 1)

def bmi_category(b):
    if b < 18.5:   return "Underweight", "#3b82f6"
    elif b < 25:   return "Normal ✓",    "#16a34a"
    elif b < 30:   return "Overweight",  "#d97706"
    else:          return "Obese",        "#dc2626"

def chart_style():
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor':   '#f8fafc',
        'axes.edgecolor':   '#e2e8f0',
        'axes.labelcolor':  '#475569',
        'xtick.color':      '#64748b',
        'ytick.color':      '#64748b',
        'text.color':       '#1e293b',
        'grid.color':       '#f1f5f9',
    })


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:0.8rem 0 0.5rem;'>
        <div style='font-size:2.6rem;'>🫀</div>
        <div style='font-family:Nunito,sans-serif; font-size:1.1rem;
                    font-weight:800; color:white; margin-top:4px;'>Smart Health Risk</div>
        <div style='font-size:0.72rem; color:#93c5fd; margin-top:2px;'>AI Prediction System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.2); margin:0.5rem 0;'>", unsafe_allow_html=True)

    disease = st.selectbox("🔬 Select Disease", ["Diabetes", "Heart Disease"])

    st.markdown("<hr style='border-color:rgba(255,255,255,0.2); margin:0.5rem 0;'>", unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.82rem; font-weight:700; color:white; margin-bottom:0.4rem;'>⚖️ BMI Calculator</div>", unsafe_allow_html=True)
    weight = st.number_input("Weight (kg)", 30, 200, 70, key="wt")
    height = st.number_input("Height (cm)", 100, 220, 170, key="ht")
    bmi_v  = bmi_calc(weight, height)
    bmi_cat, bmi_col = bmi_category(bmi_v)
    st.markdown(f"""
    <div style='background:rgba(255,255,255,0.15); border-radius:10px;
                padding:0.6rem; text-align:center; margin-top:0.3rem;'>
        <div style='font-size:1.8rem; font-weight:800; color:white;'>{bmi_v}</div>
        <div style='font-size:0.75rem; color:#bfdbfe;'>{bmi_cat}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:rgba(255,255,255,0.2); margin:0.5rem 0;'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color:#93c5fd; line-height:1.8;'>
        <b style='color:white;'>How to use:</b><br>
        1️⃣ Select disease above<br>
        2️⃣ Enter health parameters<br>
        3️⃣ Click <b>Predict</b> button<br>
        4️⃣ View risk &amp; health tips
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-bar">
    <div style='font-size:1.8rem;'>🫀</div>
    <div>
        <div style='font-family:Nunito,sans-serif; font-size:1.2rem;
                    font-weight:800; color:white; line-height:1.2;'>Smart Health Risk Predictor</div>
        <div style='font-size:0.72rem; color:#bfdbfe;'>AI-Based Diabetes &amp; Heart Disease Early Detection System</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮  Prediction", "📊  Visualization", "ℹ️  About"])


# ═══════════════════════════════════════════
# TAB 1 — PREDICTION
# ═══════════════════════════════════════════
with tab1:
    col_L, col_R = st.columns([1.1, 1], gap="medium")

    with col_L:
        st.markdown(f'<div class="card"><div class="card-title">📋 Health Parameters — {disease}</div>', unsafe_allow_html=True)

        if disease == "Diabetes":
            glucose   = st.slider("🩸 Blood Glucose Level (mg/dL)", 50, 250, 110)
            bmi_input = st.slider("⚖️ BMI (Body Mass Index)", 15.0, 50.0, 25.0, 0.1)
            age_input = st.slider("🎂 Age (years)", 18, 90, 35)
            bp_input  = st.slider("💉 Blood Pressure (mmHg)", 40, 130, 80)
            insulin   = st.slider("💊 Insulin Level (μU/mL)", 10, 300, 100)

            st.markdown("<hr style='margin:0.5rem 0; border-color:#f1f5f9;'>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Glucose", f"{glucose}", "High" if glucose >= 100 else "Normal")
            with c2:
                st.metric("BMI", f"{bmi_input}", "Check" if bmi_input >= 25 else "OK ✓")
            with c3:
                st.metric("Age", f"{age_input} yrs")

            st.markdown("</div>", unsafe_allow_html=True)
            predict_clicked = st.button("🔮 Predict Diabetes Risk")

        else:
            chol_input  = st.slider("🧪 Cholesterol (mg/dL)", 100, 400, 200)
            age_h_input = st.slider("🎂 Age (years)", 18, 90, 50)
            bp_h_input  = st.slider("💉 Blood Pressure (mmHg)", 80, 220, 130)
            hr_input    = st.slider("❤️ Resting Heart Rate (bpm)", 40, 150, 75)
            chest_map   = {
                "Typical Angina (0)":    0,
                "Atypical Angina (1)":   1,
                "Non-anginal Pain (2)":  2,
                "Asymptomatic (3)":      3
            }
            chest_label = st.selectbox("💢 Chest Pain Type", list(chest_map.keys()))
            chest_input = chest_map[chest_label]

            st.markdown("<hr style='margin:0.5rem 0; border-color:#f1f5f9;'>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Cholesterol", f"{chol_input}", "High" if chol_input >= 200 else "OK ✓")
            with c2:
                st.metric("Blood Pressure", f"{bp_h_input}", "High" if bp_h_input >= 140 else "OK ✓")
            with c3:
                st.metric("Heart Rate", f"{hr_input} bpm")

            st.markdown("</div>", unsafe_allow_html=True)
            predict_clicked = st.button("🔮 Predict Heart Disease Risk")

    with col_R:
        st.markdown('<div class="card"><div class="card-title">📈 Prediction Result</div>', unsafe_allow_html=True)

        if predict_clicked:
            import time
            with st.spinner("Analyzing health data..."):
                time.sleep(0.4)
                if disease == "Diabetes":
                    risk_pct = predict_diabetes(glucose, bmi_input, age_input, bp_input, insulin)
                else:
                    risk_pct = predict_heart(chol_input, age_h_input, bp_h_input, hr_input, chest_input)

            level, emoji, css_class, color = get_risk(risk_pct)

            st.markdown(f"""
            <div class="{css_class}">
                <div style='font-size:3rem; font-weight:800; color:{color};'>{risk_pct}%</div>
                <div style='font-size:1.1rem; font-weight:700; color:{color}; margin-top:4px;'>
                    {emoji} {level} Risk
                </div>
                <div style='font-size:0.75rem; color:#64748b; margin-top:4px;'>{disease} Risk Score</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style='margin-bottom:0.6rem;'>
                <div style='font-size:0.75rem; color:#64748b; margin-bottom:4px; font-weight:500;'>Risk Meter</div>
                <div style='background:#f1f5f9; border-radius:100px; height:14px;
                            overflow:hidden; border:1px solid #e2e8f0;'>
                    <div style='height:100%; width:{risk_pct}%; border-radius:100px;
                                background:linear-gradient(90deg,#22c55e,#f59e0b,#ef4444);'></div>
                </div>
                <div style='display:flex; justify-content:space-between;
                            font-size:0.65rem; color:#94a3b8; margin-top:2px;'>
                    <span>0% Low</span><span>30%</span><span>60%</span><span>100% High</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div style="font-size:0.85rem; font-weight:700; color:#1e40af; margin:0.5rem 0 0.3rem;">💡 Health Suggestions</div>', unsafe_allow_html=True)

            if level == "Low":
                tips = [
                    "✅ Maintain your current healthy lifestyle",
                    "🏃 Exercise regularly — 30 min/day",
                    "🥗 Keep eating a balanced diet",
                    "📅 Annual health checkup recommended",
                ]
            elif level == "Medium":
                tips = [
                    "🥦 Reduce sugar, salt and saturated fats",
                    "🏋️ Increase activity to 45 min/day",
                    "⚖️ Work towards a healthy BMI",
                    "🩺 See a doctor for detailed assessment",
                    "😴 Get 7 to 8 hours of sleep per night",
                ]
            else:
                tips = [
                    "🚨 Consult a qualified doctor immediately",
                    "💊 Get proper medical tests done",
                    "🚫 Avoid smoking, alcohol and junk food",
                    "🏥 Follow a supervised treatment plan",
                    "📋 Monitor your health parameters regularly",
                ]

            for t in tips:
                st.markdown(f'<div class="suggestion-box">{t}</div>', unsafe_allow_html=True)

        else:
            st.markdown("""
            <div style='text-align:center; padding:3rem 1rem; color:#94a3b8;'>
                <div style='font-size:3rem; margin-bottom:0.8rem;'>🔍</div>
                <div style='font-size:0.9rem; font-weight:500;'>
                    Enter health parameters on the left<br>
                    and click <b style='color:#1d4ed8;'>Predict</b> to see results
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════
# TAB 2 — VISUALIZATION
# ═══════════════════════════════════════════
with tab2:
    chart_style()
    col_v1, col_v2 = st.columns(2, gap="medium")

    with col_v1:
        # Pie chart
        st.markdown('<div class="card"><div class="card-title">🥧 Risk Level Distribution</div>', unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(4.5, 3.2))
        fig1.patch.set_facecolor('white')
        sizes   = [55, 30, 15]
        labels  = ['Low Risk\n55%', 'Medium Risk\n30%', 'High Risk\n15%']
        colors  = ['#22c55e', '#f59e0b', '#ef4444']
        explode = (0.04, 0.04, 0.08)
        ax1.pie(sizes, labels=labels, colors=colors, explode=explode,
                startangle=90,
                textprops={'fontsize': 9, 'color': '#374151'},
                wedgeprops={'linewidth': 2, 'edgecolor': 'white'})
        ax1.set_title('Sample Population Risk Levels', color='#1e40af',
                      fontsize=10, fontweight='bold', pad=8)
        st.pyplot(fig1)
        plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

        # Glucose risk curve
        st.markdown('<div class="card"><div class="card-title">📈 Glucose vs Diabetes Risk</div>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(4.5, 3))
        fig3.patch.set_facecolor('white')
        g_range = np.linspace(50, 250, 200)
        risk_c  = 1 / (1 + np.exp(-0.04 * (g_range - 120)))
        ax3.fill_between(g_range, risk_c, alpha=0.12, color='#1d4ed8')
        ax3.plot(g_range, risk_c, color='#1d4ed8', linewidth=2.2)
        ax3.axvline(100, color='#22c55e', linestyle='--', linewidth=1.3, label='Normal (<100)')
        ax3.axvline(126, color='#ef4444', linestyle='--', linewidth=1.3, label='Diabetic (>126)')
        ax3.set_xlabel('Blood Glucose (mg/dL)', fontsize=8)
        ax3.set_ylabel('Risk Probability', fontsize=8)
        ax3.set_title('Glucose vs Risk Curve', color='#1e40af', fontsize=10, fontweight='bold')
        ax3.legend(fontsize=7.5, framealpha=0.8)
        ax3.grid(alpha=0.4)
        ax3.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig3)
        plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_v2:
        # Feature importance
        st.markdown('<div class="card"><div class="card-title">📊 Feature Importance (Diabetes)</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(4.5, 3.2))
        fig2.patch.set_facecolor('white')
        features   = ['Glucose', 'BMI', 'Age', 'Blood Pressure', 'Insulin']
        importance = [0.35, 0.25, 0.20, 0.10, 0.10]
        bar_cols   = ['#1d4ed8', '#2563eb', '#3b82f6', '#60a5fa', '#93c5fd']
        bars2 = ax2.barh(features, importance, color=bar_cols, edgecolor='none', height=0.5)
        for bar, val in zip(bars2, importance):
            ax2.text(val + 0.004, bar.get_y() + bar.get_height() / 2,
                     f'{val:.0%}', va='center', fontsize=8, color='#475569')
        ax2.set_xlabel('Importance', fontsize=8)
        ax2.set_title('Diabetes Feature Importance', color='#1e40af', fontsize=10, fontweight='bold')
        ax2.set_xlim(0, 0.44)
        ax2.grid(axis='x', alpha=0.4)
        ax2.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig2)
        plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

        # Age vs heart disease
        st.markdown('<div class="card"><div class="card-title">❤️ Age vs Heart Disease Risk</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(4.5, 3))
        fig4.patch.set_facecolor('white')
        age_groups = ['18-30', '31-40', '41-50', '51-60', '61-70', '71+']
        risk_vals  = [5, 10, 22, 38, 52, 68]
        bar_cols4  = ['#22c55e', '#22c55e', '#f59e0b', '#f59e0b', '#ef4444', '#ef4444']
        bars4 = ax4.bar(age_groups, risk_vals, color=bar_cols4, edgecolor='none', width=0.55)
        for bar, val in zip(bars4, risk_vals):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'{val}%', ha='center', fontsize=8, color='#475569')
        ax4.set_xlabel('Age Group', fontsize=8)
        ax4.set_ylabel('Average Risk (%)', fontsize=8)
        ax4.set_title('Heart Disease Risk by Age', color='#1e40af', fontsize=10, fontweight='bold')
        ax4.grid(axis='y', alpha=0.4)
        ax4.spines[['top', 'right']].set_visible(False)
        patches = [
            mpatches.Patch(color='#22c55e', label='Low'),
            mpatches.Patch(color='#f59e0b', label='Medium'),
            mpatches.Patch(color='#ef4444', label='High')
        ]
        ax4.legend(handles=patches, fontsize=7.5, framealpha=0.8)
        st.pyplot(fig4)
        plt.close()
        st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════
# TAB 3 — ABOUT
# ═══════════════════════════════════════════
with tab3:
    col_a1, col_a2 = st.columns(2, gap="medium")

    with col_a1:
        st.markdown("""
        <div class="card">
        <div class="card-title">🎯 Project Overview</div>
        <p style='font-size:0.83rem; color:#475569; line-height:1.7; margin-bottom:0.8rem;'>
        <b>Smart Health Risk Predictor</b> is a machine learning system that predicts
        the risk of <b>Diabetes</b> and <b>Heart Disease</b> using basic health parameters.
        It provides risk levels and health suggestions for early detection and prevention.
        </p>

        <div style='font-size:0.82rem; font-weight:700; color:#1e40af; margin-bottom:0.4rem;'>🏆 Key Objectives</div>
        <div style='font-size:0.79rem; color:#475569; line-height:1.9; margin-bottom:0.8rem;'>
            ✅ Predict Diabetes and Heart Disease risk using ML<br>
            ✅ Display risk levels — Low / Medium / High<br>
            ✅ Provide actionable health recommendations<br>
            ✅ Enable early detection and health awareness<br>
            ✅ Simple interface — no technical knowledge needed
        </div>

        <div style='font-size:0.82rem; font-weight:700; color:#1e40af; margin-bottom:0.4rem;'>🧠 ML Models</div>
        <table style='width:100%; font-size:0.78rem; border-collapse:collapse;'>
          <tr style='background:#eff6ff;'>
            <th style='padding:6px 8px; text-align:left; color:#1e40af;'>Disease</th>
            <th style='padding:6px 8px; text-align:left; color:#1e40af;'>Algorithm</th>
            <th style='padding:6px 8px; text-align:left; color:#1e40af;'>Key Features</th>
          </tr>
          <tr style='border-top:1px solid #e2e8f0;'>
            <td style='padding:5px 8px; color:#475569;'>Diabetes</td>
            <td style='padding:5px 8px; color:#475569;'>Random Forest</td>
            <td style='padding:5px 8px; color:#475569;'>Glucose, BMI, Age, BP, Insulin</td>
          </tr>
          <tr style='border-top:1px solid #e2e8f0; background:#f8fafc;'>
            <td style='padding:5px 8px; color:#475569;'>Heart Disease</td>
            <td style='padding:5px 8px; color:#475569;'>Random Forest</td>
            <td style='padding:5px 8px; color:#475569;'>Cholesterol, Age, BP, HR, Chest</td>
          </tr>
        </table>
        </div>
        """, unsafe_allow_html=True)

    with col_a2:
        st.markdown("""
        <div class="card">
        <div class="card-title">🛠️ Technology Stack</div>
        <table style='width:100%; font-size:0.78rem; border-collapse:collapse; margin-bottom:0.8rem;'>
          <tr style='background:#eff6ff;'>
            <th style='padding:6px 8px; text-align:left; color:#1e40af;'>Tool</th>
            <th style='padding:6px 8px; text-align:left; color:#1e40af;'>Purpose</th>
          </tr>
          <tr style='border-top:1px solid #e2e8f0;'>
            <td style='padding:5px 8px; color:#1d4ed8; font-weight:600;'>Python</td>
            <td style='padding:5px 8px; color:#475569;'>Programming Language</td>
          </tr>
          <tr style='border-top:1px solid #e2e8f0; background:#f8fafc;'>
            <td style='padding:5px 8px; color:#1d4ed8; font-weight:600;'>Streamlit</td>
            <td style='padding:5px 8px; color:#475569;'>Web Interface</td>
          </tr>
          <tr style='border-top:1px solid #e2e8f0;'>
            <td style='padding:5px 8px; color:#1d4ed8; font-weight:600;'>Scikit-learn</td>
            <td style='padding:5px 8px; color:#475569;'>Machine Learning Models</td>
          </tr>
          <tr style='border-top:1px solid #e2e8f0; background:#f8fafc;'>
            <td style='padding:5px 8px; color:#1d4ed8; font-weight:600;'>NumPy</td>
            <td style='padding:5px 8px; color:#475569;'>Numerical Data Processing</td>
          </tr>
          <tr style='border-top:1px solid #e2e8f0;'>
            <td style='padding:5px 8px; color:#1d4ed8; font-weight:600;'>Matplotlib</td>
            <td style='padding:5px 8px; color:#475569;'>Charts and Visualization</td>
          </tr>
        </table>

        <div style='font-size:0.82rem; font-weight:700; color:#1e40af; margin-bottom:0.4rem;'>🏗️ System Architecture</div>
        <div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;
                    padding:0.8rem; font-size:0.74rem; color:#475569;
                    font-family:monospace; line-height:2;'>
            User Input ──► Preprocessing ──► ML Model<br>
            &nbsp;&nbsp;&nbsp;Sliders &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Scaling &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Random Forest<br>
            &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;|<br>
            &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Risk % + Level + Suggestions
        </div>

        <div class="disclaimer">
            ⚠️ <b>Disclaimer:</b> This system is for <b>educational purposes only</b>.
            It is NOT a substitute for professional medical advice.
            Always consult a qualified doctor for proper diagnosis and treatment.
        </div>
        </div>
        """, unsafe_allow_html=True)