
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Oracle",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global Styles ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@300;400;500&display=swap');

  /* ── Root tokens ── */
  :root {
    --bg:       #0a0b10;
    --surface:  #12141d;
    --border:   #1f2235;
    --accent:   #7c6af7;
    --accent2:  #f76c6c;
    --gold:     #f5c518;
    --text:     #e8eaf6;
    --muted:    #6b7280;
    --safe:     #34d399;
    --danger:   #f87171;
  }

  /* ── Base reset ── */
  html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
  }

  /* Hide Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }
  [data-testid="stToolbar"] { display: none; }

  /* ── Sidebar ── */
  [data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
  }
  [data-testid="stSidebar"] * { color: var(--text) !important; }

  /* ── Hero headline ── */
  .hero-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: clamp(2.2rem, 5vw, 4rem);
    letter-spacing: -0.03em;
    line-height: 1.1;
    background: linear-gradient(135deg, #7c6af7 0%, #a78bfa 40%, #f76c6c 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0;
  }
  .hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.18em;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 4px;
  }
  .hero-divider {
    height: 1px;
    background: linear-gradient(90deg, var(--accent) 0%, transparent 70%);
    margin: 20px 0 28px;
  }

  /* ── Metric cards ── */
  .metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 28px;
  }
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
  }
  .metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
  }
  .metric-label {
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1;
  }
  .metric-value.danger { color: var(--danger); }
  .metric-value.safe   { color: var(--safe);   }

  /* ── Result panel ── */
  .result-panel {
    border-radius: 16px;
    padding: 32px 36px;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .result-panel.churn {
    background: linear-gradient(135deg, #1a0a0a 0%, #1f0f0f 100%);
    border: 1px solid #7f1d1d;
    box-shadow: 0 0 60px rgba(248, 113, 113, 0.12);
  }
  .result-panel.stay {
    background: linear-gradient(135deg, #051a12 0%, #0a1f17 100%);
    border: 1px solid #064e3b;
    box-shadow: 0 0 60px rgba(52, 211, 153, 0.12);
  }
  .result-emoji { font-size: 3.5rem; display: block; margin-bottom: 12px; }
  .result-verdict {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
  }
  .result-verdict.churn { color: var(--danger); }
  .result-verdict.stay  { color: var(--safe);   }
  .result-detail {
    font-size: 0.75rem;
    color: var(--muted);
    letter-spacing: 0.1em;
    margin-top: 8px;
  }

  /* ── Probability bar ── */
  .prob-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 18px 0 6px;
  }
  .prob-label { font-size: 0.7rem; letter-spacing: 0.15em; color: var(--muted); width: 90px; text-align: right; }
  .prob-bar-wrap {
    flex: 1;
    height: 10px;
    background: var(--border);
    border-radius: 999px;
    overflow: hidden;
  }
  .prob-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s cubic-bezier(.22,.68,0,1.2);
  }
  .prob-bar-fill.churn { background: linear-gradient(90deg, #f87171, #f76c6c); }
  .prob-bar-fill.stay  { background: linear-gradient(90deg, #34d399, #10b981); }
  .prob-pct { font-size: 0.8rem; font-weight: 500; min-width: 44px; }

  /* ── Section headers ── */
  .section-tag {
    font-size: 0.62rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: var(--accent);
    border-left: 3px solid var(--accent);
    padding-left: 10px;
    margin: 28px 0 16px;
    display: block;
  }

  /* ── Input overrides ── */
  [data-testid="stNumberInput"] input,
  [data-testid="stSelectbox"] > div > div,
  [data-testid="stRadio"] label {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
  }
  label[data-testid="stWidgetLabel"] p,
  .stRadio label {
    font-size: 0.72rem !important;
    letter-spacing: 0.08em !important;
    color: var(--muted) !important;
    font-family: 'DM Mono', monospace !important;
  }

  /* ── Buttons ── */
  [data-testid="stButton"] > button {
    background: linear-gradient(135deg, #7c6af7, #9d78ff) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.06em !important;
    padding: 14px 36px !important;
    transition: all 0.2s !important;
    box-shadow: 0 0 30px rgba(124, 106, 247, 0.3) !important;
  }
  [data-testid="stButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 0 50px rgba(124, 106, 247, 0.5) !important;
  }

  /* ── Feature importance mini-bar ── */
  .fi-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
  }
  .fi-name { font-size: 0.7rem; color: var(--muted); width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .fi-bar-wrap { flex: 1; height: 6px; background: var(--border); border-radius: 999px; overflow: hidden; }
  .fi-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--accent), #a78bfa); }
  .fi-val { font-size: 0.68rem; color: var(--accent); min-width: 46px; text-align: right; }

  /* ── Footer ── */
  .footer-note {
    font-size: 0.62rem;
    color: var(--muted);
    letter-spacing: 0.1em;
    text-align: center;
    margin-top: 40px;
    border-top: 1px solid var(--border);
    padding-top: 20px;
  }
</style>
""", unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "Logistic.pkl")
    return joblib.load(model_path)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)


# ── Sidebar inputs ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 16px 0 24px'>
      <div style='font-family:Syne,sans-serif;font-size:1.3rem;font-weight:800;
                  background:linear-gradient(135deg,#7c6af7,#f76c6c);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  background-clip:text;'>🔮 Churn Oracle</div>
      <div style='font-size:0.62rem;letter-spacing:0.2em;color:#6b7280;text-transform:uppercase;margin-top:4px;'>
        Customer Intelligence v1.0
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<span class="section-tag">Account Info</span>', unsafe_allow_html=True)
    senior     = st.radio("Senior Citizen", ["No", "Yes"], horizontal=True)
    partner    = st.radio("Partner", ["No", "Yes"], horizontal=True)
    dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)
    tenure     = st.slider("Tenure (months)", 0, 72, 12)

    st.markdown('<span class="section-tag">Services</span>', unsafe_allow_html=True)
    phone_svc   = st.radio("Phone Service", ["No", "Yes"], horizontal=True)
    multi_lines = st.selectbox("Multiple Lines",
        ["No", "Yes", "No phone service"])
    internet    = st.selectbox("Internet Service",
        ["DSL", "Fiber optic", "No"])
    online_sec  = st.selectbox("Online Security",
        ["No", "Yes", "No internet service"])
    online_bkp  = st.selectbox("Online Backup",
        ["No", "Yes", "No internet service"])
    device_prot = st.selectbox("Device Protection",
        ["No", "Yes", "No internet service"])
    tech_sup    = st.selectbox("Tech Support",
        ["No", "Yes", "No internet service"])
    stream_tv   = st.selectbox("Streaming TV",
        ["No", "Yes", "No internet service"])
    stream_mov  = st.selectbox("Streaming Movies",
        ["No", "Yes", "No internet service"])

    st.markdown('<span class="section-tag">Billing</span>', unsafe_allow_html=True)
    contract    = st.selectbox("Contract",
        ["Month-to-month", "One year", "Two year"])
    paperless   = st.radio("Paperless Billing", ["No", "Yes"], horizontal=True)
    payment     = st.selectbox("Payment Method",
        ["Bank transfer", "Credit card",
         "Electronic check", "Mailed check"])
    monthly_chg = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, 0.5)
    total_chg   = st.number_input("Total Charges ($)", 0.0, 10000.0,
                                   round(monthly_chg * tenure, 2), 1.0)
    gender      = st.radio("Gender", ["Male", "Female"], horizontal=True)

    run_btn = st.button("⚡  Run Prediction", use_container_width=True)


# ── Feature engineering ────────────────────────────────────────────────────────
def build_features():
    row = {
        "SeniorCitizen":        1 if senior == "Yes" else 0,
        "tenure":               tenure,
        "MonthlyCharges":       monthly_chg,
        "TotalCharges":         total_chg,
        "gender_Female":        1 if gender == "Female" else 0,
        "gender_Male":          1 if gender == "Male"   else 0,
        "Partner_No":           1 if partner == "No"    else 0,
        "Partner_Yes":          1 if partner == "Yes"   else 0,
        "Dependents_No":        1 if dependents == "No" else 0,
        "Dependents_Yes":       1 if dependents == "Yes"else 0,
        "PhoneService_No":      1 if phone_svc == "No"  else 0,
        "PhoneService_Yes":     1 if phone_svc == "Yes" else 0,
        "MultipleLines_No":                 1 if multi_lines == "No"               else 0,
        "MultipleLines_No phone service":   1 if multi_lines == "No phone service" else 0,
        "MultipleLines_Yes":                1 if multi_lines == "Yes"              else 0,
        "InternetService_DSL":          1 if internet == "DSL"         else 0,
        "InternetService_Fiber optic":  1 if internet == "Fiber optic" else 0,
        "InternetService_No":           1 if internet == "No"          else 0,
        "OnlineSecurity_No":                  1 if online_sec == "No"                 else 0,
        "OnlineSecurity_No internet service": 1 if online_sec == "No internet service"else 0,
        "OnlineSecurity_Yes":                 1 if online_sec == "Yes"                else 0,
        "OnlineBackup_No":                    1 if online_bkp == "No"                 else 0,
        "OnlineBackup_No internet service":   1 if online_bkp == "No internet service"else 0,
        "OnlineBackup_Yes":                   1 if online_bkp == "Yes"                else 0,
        "DeviceProtection_No":                    1 if device_prot == "No"                 else 0,
        "DeviceProtection_No internet service":   1 if device_prot == "No internet service"else 0,
        "DeviceProtection_Yes":                   1 if device_prot == "Yes"                else 0,
        "TechSupport_No":                  1 if tech_sup == "No"                 else 0,
        "TechSupport_No internet service": 1 if tech_sup == "No internet service"else 0,
        "TechSupport_Yes":                 1 if tech_sup == "Yes"                else 0,
        "StreamingTV_No":                  1 if stream_tv == "No"                else 0,
        "StreamingTV_No internet service": 1 if stream_tv == "No internet service"else 0,
        "StreamingTV_Yes":                 1 if stream_tv == "Yes"               else 0,
        "StreamingMovies_No":                  1 if stream_mov == "No"                else 0,
        "StreamingMovies_No internet service": 1 if stream_mov == "No internet service"else 0,
        "StreamingMovies_Yes":                 1 if stream_mov == "Yes"               else 0,
        "Contract_Month-to-month": 1 if contract == "Month-to-month" else 0,
        "Contract_One year":       1 if contract == "One year"        else 0,
        "Contract_Two year":       1 if contract == "Two year"        else 0,
        "PaperlessBilling_No":  1 if paperless == "No"  else 0,
        "PaperlessBilling_Yes": 1 if paperless == "Yes" else 0,
        "PaymentMethod_Bank transfer":    1 if payment == "Bank transfer"    else 0,
        "PaymentMethod_Credit card":      1 if payment == "Credit card"      else 0,
        "PaymentMethod_Electronic check": 1 if payment == "Electronic check" else 0,
        "PaymentMethod_Mailed check":     1 if payment == "Mailed check"     else 0,
    }
    return pd.DataFrame([row])


# ── Main layout ────────────────────────────────────────────────────────────────
col_main, col_right = st.columns([3, 2], gap="large")

with col_main:
    st.markdown('<p class="hero-title">Churn Oracle</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Customer Attrition Intelligence System</p>', unsafe_allow_html=True)
    st.markdown('<div class="hero-divider"></div>', unsafe_allow_html=True)

    if not model_loaded:
        st.error(f"⚠️ Could not load model: `{load_error}`  \nEnsure `Logistic.pkl` is in the same directory.")
        st.stop()

    # ── Default / result panel ──
    if not run_btn:
        st.markdown("""
        <div style='background:#12141d;border:1px solid #1f2235;border-radius:16px;
                    padding:40px;text-align:center;'>
          <div style='font-size:3rem;margin-bottom:12px'>🔮</div>
          <div style='font-family:Syne,sans-serif;font-size:1.2rem;font-weight:700;
                      color:#6b7280;'>Configure customer profile in the sidebar</div>
          <div style='font-size:0.72rem;color:#374151;margin-top:8px;letter-spacing:0.1em;'>
            THEN HIT  ⚡ RUN PREDICTION
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        X = build_features()
        proba  = model.predict_proba(X)[0]
        pred   = model.predict(X)[0]
        p_churn = proba[1]
        p_stay  = proba[0]
        churned = bool(pred == 1)

        panel_cls  = "churn" if churned else "stay"
        emoji      = "🚨" if churned else "✅"
        verdict    = "HIGH CHURN RISK" if churned else "LIKELY TO STAY"
        detail_txt = (f"Model confidence: {p_churn*100:.1f}% churn probability"
                      if churned else
                      f"Model confidence: {p_stay*100:.1f}% retention probability")

        bar_churn = f'<div class="prob-bar-fill churn" style="width:{p_churn*100:.1f}%"></div>'
        bar_stay  = f'<div class="prob-bar-fill stay"  style="width:{p_stay*100:.1f}%"></div>'

        st.markdown(f"""
        <div class="result-panel {panel_cls}">
          <span class="result-emoji">{emoji}</span>
          <div class="result-verdict {panel_cls}">{verdict}</div>
          <div class="result-detail">{detail_txt}</div>

          <div class="prob-row" style="margin-top:24px;">
            <span class="prob-label">CHURN</span>
            <div class="prob-bar-wrap">{bar_churn}</div>
            <span class="prob-pct" style="color:#f87171;">{p_churn*100:.1f}%</span>
          </div>
          <div class="prob-row">
            <span class="prob-label">RETAIN</span>
            <div class="prob-bar-wrap">{bar_stay}</div>
            <span class="prob-pct" style="color:#34d399;">{p_stay*100:.1f}%</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Risk breakdown ──
        st.markdown('<span class="section-tag">Risk Factor Analysis</span>', unsafe_allow_html=True)

        coef     = model.coef_[0]
        feat_names = list(model.feature_names_in_)
        x_vals     = X.values[0]
        contrib    = coef * x_vals
        contrib_df = pd.DataFrame({"feature": feat_names, "contrib": contrib})
        top_risk   = contrib_df.nlargest(6, "contrib")
        top_protect= contrib_df.nsmallest(4, "contrib")

        st.markdown("**Top churn drivers for this customer:**")
        max_c = top_risk["contrib"].abs().max() or 1
        for _, r in top_risk.iterrows():
            bar_w = int(r["contrib"] / max_c * 100)
            st.markdown(f"""
            <div class="fi-row">
              <span class="fi-name">{r['feature']}</span>
              <div class="fi-bar-wrap">
                <div class="fi-bar-fill" style="width:{bar_w}%;background:linear-gradient(90deg,#f87171,#f76c6c);"></div>
              </div>
              <span class="fi-val" style="color:#f87171;">+{r['contrib']:.3f}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("**Retention anchors:**")
        max_p = top_protect["contrib"].abs().max() or 1
        for _, r in top_protect.iterrows():
            bar_w = int(abs(r["contrib"]) / max_p * 100)
            st.markdown(f"""
            <div class="fi-row">
              <span class="fi-name">{r['feature']}</span>
              <div class="fi-bar-wrap">
                <div class="fi-bar-fill" style="width:{bar_w}%;background:linear-gradient(90deg,#34d399,#10b981);"></div>
              </div>
              <span class="fi-val" style="color:#34d399;">{r['contrib']:.3f}</span>
            </div>
            """, unsafe_allow_html=True)


# ── Right column: model info & snapshot ───────────────────────────────────────
with col_right:
    st.markdown('<span class="section-tag" style="margin-top:80px">Model Info</span>', unsafe_allow_html=True)

    coef_abs = np.abs(model.coef_[0])
    st.markdown(f"""
    <div class="metric-grid" style="grid-template-columns:1fr 1fr;">
      <div class="metric-card">
        <div class="metric-label">Features</div>
        <div class="metric-value">{model.n_features_in_}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Classes</div>
        <div class="metric-value">Binary</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Max |coef|</div>
        <div class="metric-value" style="font-size:1.1rem;">{coef_abs.max():.3f}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Solver</div>
        <div class="metric-value" style="font-size:0.85rem;">{model.solver}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<span class="section-tag">Top Global Feature Weights</span>', unsafe_allow_html=True)

    feat_names = list(model.feature_names_in_)
    coef_vals  = model.coef_[0]
    fi_df = pd.DataFrame({"feature": feat_names, "weight": coef_vals})
    fi_df["abs_w"] = fi_df["weight"].abs()
    top10 = fi_df.nlargest(10, "abs_w")
    max_w = top10["abs_w"].max()

    for _, r in top10.iterrows():
        bar_w = int(r["abs_w"] / max_w * 100)
        clr   = "#f87171" if r["weight"] > 0 else "#34d399"
        sign  = "+" if r["weight"] > 0 else ""
        st.markdown(f"""
        <div class="fi-row">
          <span class="fi-name">{r['feature']}</span>
          <div class="fi-bar-wrap">
            <div class="fi-bar-fill" style="width:{bar_w}%;background:{clr};opacity:0.85;"></div>
          </div>
          <span class="fi-val" style="color:{clr};">{sign}{r['weight']:.3f}</span>
        </div>
        """, unsafe_allow_html=True)

    if run_btn:
        st.markdown('<span class="section-tag">Input Summary</span>', unsafe_allow_html=True)
        summary = {
            "Tenure": f"{tenure} months",
            "Monthly $": f"${monthly_chg:.2f}",
            "Total $":   f"${total_chg:.2f}",
            "Internet":  internet,
            "Contract":  contract,
            "Payment":   payment,
        }
        rows_html = "".join(
            f"<tr><td style='color:#6b7280;font-size:0.7rem;padding:6px 0;border-bottom:1px solid #1f2235;'>"
            f"{k}</td><td style='font-size:0.72rem;text-align:right;border-bottom:1px solid #1f2235;padding:6px 0;'>"
            f"{v}</td></tr>"
            for k, v in summary.items()
        )
        st.markdown(f"""
        <table style='width:100%;border-collapse:collapse;'>{rows_html}</table>
        """, unsafe_allow_html=True)

st.markdown('<div class="footer-note">CHURN ORACLE · Logistic Regression Model · Telecom Attrition Intelligence</div>',
            unsafe_allow_html=True)