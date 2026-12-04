import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="4Ps Compliance Risk Monitoring", page_icon="📊", layout="wide")

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "4ps_household_sample.csv"
LOGO_PATH = ROOT / "assets" / "logo.svg"

NAVY = "#123B68"
BLUE = "#2F80C9"
GREEN = "#35A66F"
ORANGE = "#F2A93B"
RED = "#D9535D"
PALE = "#F3F7FB"

st.markdown(f"""
<style>
.stApp {{ background: #F4F7FB; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; }}
section[data-testid="stSidebar"] {{ background: #102F53; }}
section[data-testid="stSidebar"] * {{ color: white !important; }}
div[data-testid="stMetric"] {{ background: white; border: 1px solid #E4EAF1; padding: 15px 17px; border-radius: 12px; box-shadow: 0 2px 8px rgba(18,59,104,.05); }}
h1,h2,h3 {{ color: {NAVY}; }}
.card-title {{ color:{NAVY}; font-weight:700; }}
.small-note {{ color:#66788A; font-size: .86rem; }}
div[data-testid="stDataFrame"] {{ background:white; border-radius:10px; }}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=115)
    st.markdown("## 4Ps Monitoring")
    st.caption("Veruela, Agusan del Sur")
    page = st.radio("NAVIGATION", ["Dashboard", "Household Profiles", "Risk Classification", "Model Performance", "About"])
    st.markdown("---")
    st.caption("DEMO DATASET")
    st.caption("Synthetic records only")

st.markdown(f"""
<div style="background:linear-gradient(100deg,{NAVY},#1D5688);padding:20px 24px;border-radius:15px;color:white;margin-bottom:18px">
<div style="font-size:13px;opacity:.85;letter-spacing:1px">PANTAWID PAMILYANG PILIPINO PROGRAM</div>
<div style="font-size:27px;font-weight:750">4Ps Compliance Risk Monitoring</div>
<div style="font-size:14px;opacity:.9">Household profiling and decision support dashboard · Veruela, Agusan del Sur</div>
</div>
""", unsafe_allow_html=True)

# Sidebar filters are applied to all analysis views.
with st.sidebar:
    barangay_options = sorted(df["Barangay"].unique().tolist())
    selected_barangays = st.multiselect("Filter by barangay", barangay_options, default=barangay_options)
    risk_options = ["Low", "Medium", "High"]
    selected_risks = st.multiselect("Filter by risk level", risk_options, default=risk_options)

filtered = df[df["Barangay"].isin(selected_barangays) & df["Risk_Level"].isin(selected_risks)].copy()

def risk_color_map():
    return {"Low": GREEN, "Medium": ORANGE, "High": RED}

def show_metrics(data):
    total = len(data)
    counts = data["Risk_Level"].value_counts()
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Households", f"{total:,}")
    c2.metric("Low Risk", f"{counts.get('Low',0):,}", f"{(counts.get('Low',0)/total*100 if total else 0):.1f}%")
    c3.metric("Medium Risk", f"{counts.get('Medium',0):,}", f"{(counts.get('Medium',0)/total*100 if total else 0):.1f}%")
    c4.metric("High Risk", f"{counts.get('High',0):,}", f"{(counts.get('High',0)/total*100 if total else 0):.1f}%")

if page == "Dashboard":
    st.subheader("Dashboard Overview")
    show_metrics(filtered)
    left, right = st.columns([1.05,1])
    with left:
        st.markdown("**Compliance risk distribution**")
        if len(filtered):
            counts = filtered["Risk_Level"].value_counts().reindex(["Low","Medium","High"], fill_value=0).reset_index()
            counts.columns = ["Risk Level","Households"]
            fig = px.pie(counts, names="Risk Level", values="Households", hole=.58,
                         color="Risk Level", color_discrete_map=risk_color_map())
            fig.update_layout(margin=dict(t=10,b=10,l=5,r=5), legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No records match the selected filters.")
    with right:
        st.markdown("**Households by barangay**")
        b = filtered.groupby("Barangay").size().reset_index(name="Households").sort_values("Households")
        fig = px.bar(b, x="Households", y="Barangay", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(margin=dict(t=10,b=10,l=5,r=5), xaxis_title="Households", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.markdown("**Household size distribution**")
        fig = px.histogram(filtered, x="Household_Size", nbins=8, color_discrete_sequence=[BLUE])
        fig.update_layout(margin=dict(t=10,b=10), xaxis_title="Household size", yaxis_title="Number of households")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown("**Monthly income distribution**")
        fig = px.histogram(filtered, x="Monthly_Income_PHP", nbins=10, color_discrete_sequence=[GREEN])
        fig.update_layout(margin=dict(t=10,b=10), xaxis_title="Monthly income (PHP)", yaxis_title="Number of households")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Recent household records**")
    st.dataframe(filtered[["HH_ID","Barangay","Household_Size","Monthly_Income_PHP","Years_In_4Ps","Risk_Level"]].head(12),
                 use_container_width=True, hide_index=True)

elif page == "Household Profiles":
    st.subheader("Household Profiles")
    show_metrics(filtered)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("**Household head education**")
        edu = filtered["Household_Head_Education"].value_counts().reset_index()
        edu.columns = ["Education","Households"]
        st.plotly_chart(px.bar(edu, x="Education", y="Households", color_discrete_sequence=[BLUE]), use_container_width=True)
    with c2:
        st.markdown("**Income source**")
        inc = filtered["Income_Source"].value_counts().reset_index()
        inc.columns = ["Income source","Households"]
        st.plotly_chart(px.bar(inc, x="Income source", y="Households", color_discrete_sequence=[GREEN]), use_container_width=True)
    st.markdown("**Household profile records**")
    st.dataframe(filtered[["HH_ID","Barangay","Household_Size","Household_Head_Age","Household_Head_Education",
                           "Monthly_Income_PHP","Income_Source","Children_Aged_0_5","Children_In_School",
                           "Pregnant_Member","Years_In_4Ps","Monthly_Grant_PHP"]], use_container_width=True, hide_index=True)

elif page == "Risk Classification":
    st.subheader("Compliance Risk Classification")
    show_metrics(filtered)
    st.caption("Risk labels in this demonstration dataset follow the proposal's illustrative thresholds: Low = 0–1, Medium = 2–4, High = 5+ non-compliant months.")
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("**Risk level by barangay**")
        cross = filtered.groupby(["Barangay","Risk_Level"]).size().reset_index(name="Households")
        fig = px.bar(cross, x="Barangay", y="Households", color="Risk_Level",
                     color_discrete_map=risk_color_map(), barmode="stack")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("**Non-compliant months (12 months)**")
        fig = px.histogram(filtered, x="Non_Compliant_Months_12M", color="Risk_Level",
                           color_discrete_map=risk_color_map(), nbins=12)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Classified households**")
    st.dataframe(filtered[["HH_ID","Barangay","Non_Compliant_Months_12M","Risk_Level"]], use_container_width=True, hide_index=True)

elif page == "Model Performance":
    st.subheader("Random Forest Model Performance")
    st.caption("The target is Risk_Level. Non_Compliant_Months_12M is excluded from model predictors because it is used to create the risk label.")
    feature_cols = ["Barangay","Household_Size","Household_Head_Age","Household_Head_Education",
                    "Monthly_Income_PHP","Income_Source","Children_Aged_0_5","Children_In_School",
                    "Pregnant_Member","Years_In_4Ps","Monthly_Grant_PHP",
                    "Monthly_School_Attendance_Percent","Health_Center_Visits_12M","FDS_Attendance_12M"]
    X = df[feature_cols]
    y = df["Risk_Level"]
    cat_cols = ["Barangay","Household_Head_Education","Income_Source","Pregnant_Member"]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
    ])
    model = Pipeline([("prep", pre), ("rf", RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced"))])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.30, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test,pred)
    prec = precision_score(y_test,pred,average="weighted",zero_division=0)
    rec = recall_score(y_test,pred,average="weighted",zero_division=0)
    f1 = f1_score(y_test,pred,average="weighted",zero_division=0)
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc*100:.1f}%")
    m2.metric("Precision", f"{prec*100:.1f}%")
    m3.metric("Recall", f"{rec*100:.1f}%")
    m4.metric("F1-score", f"{f1*100:.1f}%")
    st.caption("Metrics are calculated from the included synthetic sample dataset and are for software demonstration only.")
    left,right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        labels = ["Low","Medium","High"]
        cm = confusion_matrix(y_test,pred,labels=labels)
        fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual", color="Count"))
        fig.update_layout(margin=dict(t=15,b=10))
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("**Feature importance**")
        rf = model.named_steps["rf"]
        names = model.named_steps["prep"].get_feature_names_out()
        imp = pd.DataFrame({"Feature":names,"Importance":rf.feature_importances_}).sort_values("Importance").tail(10)
        imp["Feature"] = imp["Feature"].str.replace("num__","",regex=False).str.replace("cat__","",regex=False)
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(margin=dict(t=15,b=10), yaxis_title="")
        st.plotly_chart(fig,use_container_width=True)

else:
    st.subheader("About This Project")
    st.markdown("""
    This prototype demonstrates a decision support dashboard for household profiling and 4Ps program compliance risk monitoring in selected barangays of Veruela, Agusan del Sur.

    **Proposed method:** Random Forest Classification.

    **Risk categories (illustrative proposal thresholds):**
    - Low Risk: 0–1 non-compliant months
    - Medium Risk: 2–4 non-compliant months
    - High Risk: 5 or more non-compliant months

    **Important data notice:** The included CSV contains 300 synthetic records generated only for interface and code testing. It is not official DSWD data and must not be used to make decisions about real beneficiaries. Replace it only with authorized, anonymized records after receiving the required approvals.
    """)
    st.warning("This dashboard is a prototype. It does not determine eligibility, suspend grants, or remove households from the 4Ps program.")
