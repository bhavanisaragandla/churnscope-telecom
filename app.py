import lightgbm as lgb
import pandas as pd
import streamlit as st

st.set_page_config(page_title="No-Churn Telecom", page_icon="📞", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data.csv.gz")


@st.cache_resource
def load_model():
    return lgb.Booster(model_file="model.txt")


df, model = load_data(), load_model()

st.title("📞 No-Churn Telecom: Churn Analytics")
st.warning("Demo only. The model's test ROC-AUC is about 0.50 (random guessing), "
           "so risk scores must not be used for real decisions.")

overview, lookup, predict, findings = st.tabs(
    ["Overview", "Customer lookup", "Try the model", "Model findings"])

with overview:
    partners = sorted(df["telecom_partner"].unique())
    chosen = st.multiselect("Telecom partner", partners, default=partners)
    view = df[df["telecom_partner"].isin(chosen)]
    if view.empty:
        st.info("Select at least one partner.")
    else:
        a, b, c = st.columns(3)
        a.metric("Customers", f"{len(view):,}")
        b.metric("Churn rate", f"{view['churn'].mean():.2%}")
        c.metric("Flagged YES", f"{int(view['CHURN-FLAG'].sum()):,}")
        st.subheader("Churn rate by partner (%)")
        st.bar_chart(view.groupby("telecom_partner")["churn"].mean() * 100)
        st.subheader("Churn rate by state (%)")
        st.bar_chart(view.groupby("state")["churn"].mean() * 100)

with lookup:
    cid = st.number_input("Customer ID", int(df["customer_id"].min()),
                          int(df["customer_id"].max()), step=1)
    row = df[df["customer_id"] == cid].drop(columns="churn")
    st.dataframe(row, hide_index=True)

with predict:
    with st.form("predict"):
        left, right = st.columns(2)
        values = {
            "telecom_partner": left.selectbox("Partner", sorted(df["telecom_partner"].unique())),
            "gender": left.selectbox("Gender", sorted(df["gender"].unique())),
            "state": left.selectbox("State", sorted(df["state"].unique())),
            "city": left.selectbox("City", sorted(df["city"].unique())),
            "age": right.number_input("Age", 18, 74, 35),
            "num_dependents": right.number_input("Dependents", 0, 4, 1),
            "estimated_salary": right.number_input("Estimated salary", 20000, 150000, 85000),
            "calls_made": right.number_input("Calls made", 0, 108, 49),
            "sms_sent": right.number_input("SMS sent", 0, 53, 24),
            "data_used": right.number_input("Data used", 0, 10991, 5000),
            "tenure_days": right.number_input("Tenure (days)", 0, 1219, 600),
        }
        submitted = st.form_submit_button("Get score")
    if submitted:
        row = dict.fromkeys(model.feature_name(), 0)
        for name, value in values.items():
            if name in row:
                row[name] = value
            else:
                # LightGBM stores spaces in column names as underscores
                key = f"{name}_{value}".replace(" ", "_")
                if key in row:
                    row[key] = 1
        score = model.predict(pd.DataFrame([row]))[0] * 100
        st.metric("Model score (0-100)", f"{score:.1f}")
        st.caption("This is not a real churn probability: the model cannot "
                   "separate churners from non-churners.")

with findings:
    st.markdown("""
- Eight models scored about **0.50 ROC-AUC**, the same as a dummy baseline.
- An artificial signal raised it to about 0.76, so the pipeline works.
- The available columns carry almost no information about churn.
- **Next step:** collect complaints, support calls, billing, plan and network data.
""")
