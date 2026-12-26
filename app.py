import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import auc, roc_curve

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺", layout="wide")

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
NICE = {"Pregnancies": "Pregnancies", "Glucose": "Glucose", "BloodPressure": "Blood pressure",
        "SkinThickness": "Skin thickness", "Insulin": "Insulin", "BMI": "BMI",
        "DiabetesPedigreeFunction": "Family history score", "Age": "Age"}
MODEL_COLS = ["Logistic Regression", "Random Forest", "XGBoost"]

INK = "#12263A"
TEAL = "#0E7C86"
GREY = "#5B6B7A"
LINE = "#DDE5EA"
GREEN, AMBER, RED = "#2F9E6B", "#E0A100", "#D64545"
TINT = {GREEN: "#E6F5EE", AMBER: "#FFF4D6", RED: "#FDEAEA"}

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;700;800&display=swap');
h1, h2, h3, .hero h1 {{font-family: 'Manrope', sans-serif;}}
.block-container {{padding-top: 2rem; max-width: 1180px;}}
footer {{visibility: hidden;}}
.hero {{background: white; border: 1px solid {LINE}; border-left: 6px solid {TEAL};
        border-radius: 6px 14px 14px 6px; padding: 1.5rem 1.8rem; margin-bottom: 1.3rem;}}
.hero h1 {{color: {INK}; margin: 0; font-size: 2rem; font-weight: 800;}}
.hero p {{color: {GREY}; margin: .45rem 0 0 0; font-size: 1.02rem;}}
.kpi {{background: white; border: 1px solid {LINE}; border-radius: 10px; padding: .9rem 1.1rem;}}
.kpi .l {{font-size: .82rem; color: {GREY};}}
.kpi .v {{font-size: 1.7rem; font-weight: 800; color: {TEAL}; font-family: 'Manrope', sans-serif;}}
.card {{background: white; border: 1px solid {LINE}; border-radius: 10px; padding: 1rem 1.25rem; height: 100%;}}
.card h4 {{margin: 0 0 .45rem 0; color: {INK}; font-family: 'Manrope', sans-serif;}}
.step {{background: white; border: 1px solid {LINE}; border-radius: 10px; padding: .9rem; height: 100%;}}
.step .n {{width: 28px; height: 28px; line-height: 28px; border-radius: 50%; background: {TEAL};
           color: white; font-weight: 700; text-align: center; margin-bottom: .4rem;}}
.step .t {{font-weight: 700; color: {INK};}}
.step .d {{font-size: .84rem; color: {GREY};}}
.result {{border-radius: 10px; padding: 1.2rem 1.5rem; margin: .4rem 0 1rem 0; border-left: 8px solid;}}
.result .big {{font-size: 1.7rem; font-weight: 800; color: {INK}; font-family: 'Manrope', sans-serif;}}
.result .sub {{color: {INK}; margin-top: .25rem;}}
.note {{background: #EEF6F7; border: 1px solid #CFE3E6; border-radius: 10px; padding: .8rem 1.1rem;
        color: {INK}; font-size: .92rem;}}
div.stButton > button {{border-radius: 8px; font-weight: 700; padding: .5rem 1.5rem;}}
</style>
""",
    unsafe_allow_html=True,
)


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


def style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13, color=INK))
    return fig


@st.cache_resource
def load_model():
    return joblib.load("diabetes_model.joblib")


@st.cache_data
def load_scores():
    return pd.read_csv("test_scores.csv")


@st.cache_data
def load_data():
    return pd.read_csv("diabetes_data.csv")


model = load_model()
scores = load_scores()
data = load_data()
medians = data[FEATURES].median()


def predict(values):
    X = pd.DataFrame([values], columns=FEATURES).astype(float)
    return float(model.predict_proba(X)[0][1])


def impacts(values, base):
    out = {}
    for f in FEATURES:
        if pd.isna(values[f]):
            out[f] = 0.0
            continue
        alt = dict(values)
        alt[f] = float(medians[f])
        out[f] = base - predict(alt)
    return pd.Series(out)


def risk_level(p, t):
    if p >= t:
        return "High", RED
    if p >= t * 0.6:
        return "Moderate", AMBER
    return "Low", GREEN


def eval_at(t, col="Random Forest"):
    y = scores["Outcome"].values
    pred = (scores[col].values >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / len(y)
    return tp, fp, fn, tn, acc, prec, rec, f1


def donut(values, labels, colors, title=""):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.6,
                           marker=dict(colors=colors), textinfo="percent"))
    fig.update_layout(title=title)
    return style(fig, 320)


# ---------------- Session defaults for the input form ----------------
DEFAULTS = {"preg": 3, "glu": 117.0, "bp": 72.0, "skin": 29.0, "ins": 125.0,
            "bmi": 32.0, "dpf": 0.37, "age": 33}
UNKNOWN = ["unk_glu", "unk_bp", "unk_skin", "unk_ins", "unk_bmi", "unk_dpf"]
PRESETS = {
    "Enter my own values": None,
    "Example: lower-risk profile": {"preg": 1, "glu": 90.0, "bp": 70.0, "skin": 23.0, "ins": 80.0,
                                    "bmi": 24.0, "dpf": 0.25, "age": 25},
    "Example: higher-risk profile": {"preg": 6, "glu": 165.0, "bp": 78.0, "skin": 35.0, "ins": 200.0,
                                     "bmi": 37.0, "dpf": 0.70, "age": 50},
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
for k in UNKNOWN:
    st.session_state.setdefault(k, False)
st.session_state.setdefault("preset", "Enter my own values")


def apply_preset():
    p = PRESETS.get(st.session_state["preset"])
    if p:
        for k, v in p.items():
            st.session_state[k] = v
        for k in UNKNOWN:
            st.session_state[k] = False


# ---------------- Sidebar ----------------
st.sidebar.markdown("## 🩺 Diabetes Risk")
page = st.sidebar.radio("Navigation", ["🏠 Home", "🩺 Risk Check", "📊 Model Performance",
                                       "📈 Data Insights", "ℹ️ About"])
st.sidebar.divider()
threshold = st.sidebar.slider("Risk threshold", 0.20, 0.80, 0.50, 0.05)
st.sidebar.caption("A score at or above the threshold is labelled High risk. Lower threshold = more "
                   "people flagged (higher Recall) but more false alarms.")
st.sidebar.divider()
st.sidebar.caption("Educational project. Not a medical diagnosis.")

# ---------------- Home ----------------
if page == "🏠 Home":
    hero("Early Diabetes Risk Prediction",
         "Enter a few health measurements and a machine learning model estimates the risk of diabetes, "
         "then shows which values pushed the score up or down.")

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Patients in dataset", "768")
    kpi(c2, "Health measurements", "8")
    kpi(c3, "Diabetes cases", "34.9%")
    kpi(c4, "Final model", "Random Forest")

    st.markdown("### How it works")
    steps = [("1", "Enter values", "Glucose, BMI, age and more. Unknown values are allowed."),
             ("2", "Fill gaps", "Missing values are filled with typical values."),
             ("3", "Predict", "Random Forest gives a risk score from 0 to 100%."),
             ("4", "Explain", "See which values raised or lowered the score.")]
    for c, (n, t, d) in zip(st.columns(4), steps):
        c.markdown(f'<div class="step"><div class="n">{n}</div><div class="t">{t}</div>'
                   f'<div class="d">{d}</div></div>', unsafe_allow_html=True)

    st.markdown("### Data and algorithms")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(donut([500, 268], ["No diabetes", "Diabetes"], [GREEN, RED], "Patients in the dataset"))
    with right:
        card("Three models compared (5-fold cross-validation)",
             "<b>Logistic Regression:</b> a simple formula. ROC-AUC 0.844.<br>"
             "<b>Random Forest (used in this app):</b> many trees vote. Best accuracy 0.777 and recall 0.738.<br>"
             "<b>XGBoost:</b> trees fix the previous trees' mistakes. ROC-AUC 0.820.")
        st.write("")
        card("An honest result",
             "All three models perform almost the same (accuracy 73 to 78%). With only 768 patients, "
             "that is the normal range for this dataset.")
    st.info("Open **Risk Check** from the menu to try the model.")

# ---------------- Risk Check ----------------
elif page == "🩺 Risk Check":
    hero("Risk Check", "Enter the measurements you know. Tick \"Not sure\" for anything you do not have.")
    st.markdown('<div class="note"><b>Educational use only.</b> This is a student project, not a medical '
                'tool. The model was trained on women aged 21 and above of Pima heritage, so the score '
                'does not apply to everyone. Only a doctor can diagnose diabetes.</div>',
                unsafe_allow_html=True)
    st.write("")
    st.selectbox("Quick example", list(PRESETS.keys()), key="preset", on_change=apply_preset)

    c1, c2 = st.columns(2)
    with c1:
        preg = st.number_input("Pregnancies", min_value=0, max_value=17, step=1, key="preg")
        glu = st.number_input("Glucose (mg/dL)", min_value=40.0, max_value=300.0, step=1.0, key="glu",
                              disabled=st.session_state["unk_glu"])
        st.checkbox("Not sure", key="unk_glu")
        bp = st.number_input("Blood pressure, diastolic (mm Hg)", min_value=20.0, max_value=130.0,
                             step=1.0, key="bp", disabled=st.session_state["unk_bp"])
        st.checkbox("Not sure", key="unk_bp")
        skin = st.number_input("Skin thickness (mm)", min_value=5.0, max_value=100.0, step=1.0,
                               key="skin", disabled=st.session_state["unk_skin"])
        st.checkbox("Not sure", key="unk_skin")
    with c2:
        ins = st.number_input("Insulin (mu U/ml)", min_value=10.0, max_value=900.0, step=5.0,
                              key="ins", disabled=st.session_state["unk_ins"])
        st.checkbox("Not sure", key="unk_ins")
        bmi = st.number_input("BMI", min_value=12.0, max_value=70.0, step=0.5, key="bmi",
                              disabled=st.session_state["unk_bmi"])
        st.checkbox("Not sure", key="unk_bmi")
        dpf = st.number_input("Family history score (diabetes pedigree function)", min_value=0.05,
                              max_value=2.5, step=0.05, key="dpf", disabled=st.session_state["unk_dpf"])
        st.checkbox("Not sure", key="unk_dpf")
        age = st.number_input("Age (years)", min_value=21, max_value=90, step=1, key="age")

    if st.button("Calculate risk", type="primary"):
        values = {
            "Pregnancies": float(preg),
            "Glucose": np.nan if st.session_state["unk_glu"] else float(glu),
            "BloodPressure": np.nan if st.session_state["unk_bp"] else float(bp),
            "SkinThickness": np.nan if st.session_state["unk_skin"] else float(skin),
            "Insulin": np.nan if st.session_state["unk_ins"] else float(ins),
            "BMI": np.nan if st.session_state["unk_bmi"] else float(bmi),
            "DiabetesPedigreeFunction": np.nan if st.session_state["unk_dpf"] else float(dpf),
            "Age": float(age),
        }
        p = predict(values)
        level, color = risk_level(p, threshold)
        msg = {"High": "The score is high. Please consider getting a proper blood test from a doctor.",
               "Moderate": "The score is moderate. Healthy habits and regular check-ups help.",
               "Low": "The score is low. Keep up healthy habits."}[level]
        st.markdown(
            f'<div class="result" style="background:{TINT[color]}; border-left-color:{color}">'
            f'<div class="big">{level} risk &nbsp;({p * 100:.0f}%)</div>'
            f'<div class="sub">{msg}</div></div>', unsafe_allow_html=True)

        n_unknown = int(sum(pd.isna(v) for v in values.values()))
        if n_unknown:
            st.caption(f"{n_unknown} value(s) were not provided, so the model used typical values for them.")

        left, right = st.columns([2, 3])
        with left:
            t100 = threshold * 100
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%"},
                title={"text": "Model risk score"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": INK},
                       "steps": [{"range": [0, t100 * 0.6], "color": TINT[GREEN]},
                                 {"range": [t100 * 0.6, t100], "color": TINT[AMBER]},
                                 {"range": [t100, 100], "color": TINT[RED]}]}))
            st.plotly_chart(style(fig, 300))
        with right:
            imp = impacts(values, p)
            top = imp.reindex(imp.abs().sort_values(ascending=False).head(8).index)
            top = top[top.abs() > 0]
            if len(top):
                fig = go.Figure(go.Bar(
                    x=(top.values * 100)[::-1], y=[NICE[i] for i in top.index][::-1], orientation="h",
                    marker_color=[RED if v > 0 else GREEN for v in top.values[::-1]]))
                fig.update_layout(title="What moved the score (percentage points)")
                st.plotly_chart(style(fig, 300))
                st.caption("Each bar compares your value with a typical value. Red = raises the score. "
                           "Green = lowers it.")
            else:
                st.caption("Not enough values were given to explain the score.")

# ---------------- Model Performance ----------------
elif page == "📊 Model Performance":
    hero("Model Performance", "Three algorithms compared on the same data.")

    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    test_vals = {"Logistic Regression": [0.734, 0.603, 0.704, 0.650, 0.813],
                 "Random Forest": [0.740, 0.606, 0.741, 0.667, 0.816],
                 "XGBoost": [0.766, 0.641, 0.759, 0.695, 0.830]}
    colors = {"Logistic Regression": "#94A3B8", "Random Forest": TEAL, "XGBoost": "#7C5CBF"}
    fig = go.Figure([go.Bar(name=m, x=metrics, y=v, marker_color=colors[m], text=v, textposition="outside")
                     for m, v in test_vals.items()])
    fig.update_layout(barmode="group", title="Test set results (154 patients, 54 with diabetes)",
                      yaxis=dict(range=[0, 1.05]))
    st.plotly_chart(style(fig, 380))

    st.markdown("### 5-fold cross-validation (training data, mean and spread)")
    cv = pd.DataFrame({
        "Model": MODEL_COLS,
        "Accuracy": ["0.762 ± 0.011", "0.777 ± 0.014", "0.751 ± 0.019"],
        "Precision": ["0.649 ± 0.026", "0.663 ± 0.030", "0.626 ± 0.029"],
        "Recall": ["0.701 ± 0.039", "0.738 ± 0.028", "0.715 ± 0.059"],
        "F1": ["0.672 ± 0.013", "0.698 ± 0.010", "0.666 ± 0.030"],
        "ROC-AUC": ["0.844 ± 0.016", "0.837 ± 0.023", "0.820 ± 0.027"],
    })
    st.dataframe(cv, hide_index=True)
    st.markdown('<div class="note">The test set has only 54 patients with diabetes, so one patient changes '
                'Recall by about 2%. Cross-validation is more reliable, and in it Random Forest is slightly '
                'ahead on most metrics. That is why Random Forest is used in this app. In short, the '
                'three models are very close.</div>', unsafe_allow_html=True)

    st.markdown(f"### Random Forest at risk threshold {threshold:.2f}")
    tp, fp, fn, tn, acc, prec, rec, f1 = eval_at(threshold)
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Accuracy", f"{acc:.3f}")
    kpi(c2, "Precision", f"{prec:.3f}")
    kpi(c3, "Recall", f"{rec:.3f}")
    kpi(c4, "F1", f"{f1:.3f}")
    st.write("")

    left, right = st.columns(2)
    with left:
        cm = np.array([[tn, fp], [fn, tp]])
        norm = cm / cm.sum(axis=1, keepdims=True)
        fig = go.Figure(go.Heatmap(z=norm, x=["No diabetes", "Diabetes"], y=["No diabetes", "Diabetes"],
                                   colorscale="Teal", showscale=False, text=cm, texttemplate="%{text}",
                                   zmin=0, zmax=1))
        fig.update_layout(title="Confusion matrix (rows = actual, columns = predicted)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 360))
        st.caption(f"{fn} patients with diabetes were missed and {fp} were flagged without diabetes.")
    with right:
        fig = go.Figure()
        for m in MODEL_COLS:
            fpr, tpr, _ = roc_curve(scores["Outcome"], scores[m])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{m} (AUC {auc(fpr, tpr):.2f})",
                                     line=dict(color=colors[m], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random guess",
                                 line=dict(color="#9CA3AF", dash="dash")))
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        st.plotly_chart(style(fig, 360))

    st.markdown("### Which measurements matter most (Random Forest)")
    importance = pd.Series(model.named_steps["model"].feature_importances_, index=FEATURES)
    importance = importance.sort_values()
    fig = go.Figure(go.Bar(x=importance.values, y=[NICE[i] for i in importance.index],
                           orientation="h", marker_color=TEAL))
    st.plotly_chart(style(fig, 340))

# ---------------- Data Insights ----------------
elif page == "📈 Data Insights":
    hero("Data Insights", "What the data looks like and what makes this problem hard.")

    left, right = st.columns(2)
    with left:
        feat = st.selectbox("Compare a measurement", ["Glucose", "BMI", "Age", "Insulin", "BloodPressure"],
                            format_func=lambda x: NICE[x])
        fig = go.Figure()
        for o, name, col in [(0, "No diabetes", GREEN), (1, "Diabetes", RED)]:
            fig.add_trace(go.Histogram(x=data.loc[data["Outcome"] == o, feat].dropna(), name=name,
                                       marker_color=col, opacity=0.6, histnorm="probability density"))
        fig.update_layout(barmode="overlay", title=f"{NICE[feat]} by outcome")
        st.plotly_chart(style(fig, 340))
    with right:
        st.plotly_chart(donut([500, 268], ["No diabetes", "Diabetes"], [GREEN, RED], "Class balance"))

    st.markdown("### Hidden missing values")
    miss = (data[FEATURES].isnull().mean() * 100).round(1).sort_values()
    miss = miss[miss > 0]
    fig = go.Figure(go.Bar(x=miss.values, y=[NICE[i] for i in miss.index], orientation="h",
                           marker_color=AMBER, text=[f"{v}%" for v in miss.values], textposition="outside"))
    fig.update_layout(title="Share of values that were recorded as 0 (impossible), treated as missing",
                      xaxis=dict(range=[0, 60]))
    st.plotly_chart(style(fig, 300))
    st.caption("A glucose or BMI of 0 is impossible, so these zeros mean the value was not measured. "
               "They were turned into empty values and filled using the median of the training data only.")

    st.markdown("### Correlation with diabetes")
    corr = data.corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=[NICE.get(c, c) for c in corr.columns],
                               y=[NICE.get(c, c) for c in corr.columns], colorscale="RdBu_r",
                               zmid=0, text=corr.round(2).values, texttemplate="%{text}"))
    st.plotly_chart(style(fig, 520))
    st.caption("Glucose has the strongest link with the outcome (0.49), then BMI (0.31) and insulin (0.30).")

# ---------------- About ----------------
else:
    hero("About this project", "Goal, data, method and limitations.")
    a, b = st.columns(2)
    with a:
        card("Goal and dataset",
             "Estimate the risk of diabetes from simple health measurements.<br><br>"
             "<b>Dataset:</b> Pima Indians Diabetes Database (National Institute of Diabetes and Digestive "
             "and Kidney Diseases), 768 women aged 21 and above.")
        st.write("")
        card("Method",
             "Zeros in Glucose, Blood pressure, Skin thickness, Insulin and BMI were treated as missing and "
             "filled with the median inside a pipeline, so no test data leaks into training. Logistic "
             "Regression also uses scaling. 80/20 stratified split and 5-fold cross-validation.<br><br>"
             "<b>Metrics:</b> Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix.")
    with b:
        card("Algorithms",
             "<b>Logistic Regression:</b> a formula that turns the measurements into a probability.<br>"
             "<b>Random Forest:</b> many decision trees vote together (used in this app).<br>"
             "<b>XGBoost:</b> trees built one after another, each fixing earlier mistakes.<br><br>"
             "<b>Tech stack:</b> Python, pandas, scikit-learn, XGBoost, Plotly, Streamlit, GitHub.")
        st.write("")
        card("Limitations",
             "Only 768 patients, all women of Pima heritage, so results may not apply to other groups.<br>"
             "About half of the insulin values and a third of the skin thickness values were missing.<br>"
             "Accuracy of about 75% means the model makes mistakes.<br>"
             "<b>This is a learning project. It is not a medical device and must not be used to diagnose "
             "or rule out diabetes.</b>")
