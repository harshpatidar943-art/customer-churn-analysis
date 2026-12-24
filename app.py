import os, subprocess, sys
import sqlite3, joblib, pandas as pd, streamlit as st

# first run (e.g. on Streamlit Cloud): build database and model
if not (os.path.exists("model.joblib") and os.path.exists("churn.db")):
    subprocess.run([sys.executable, "train.py"], check=True)

st.set_page_config(page_title="Customer Churn Analysis", layout="wide")
st.title("Customer Churn Analysis")

@st.cache_data
def query(sql):
    with sqlite3.connect("churn.db") as con:
        return pd.read_sql(sql, con)

kpi = query("""SELECT COUNT(*) n, AVG(Churn='Yes')*100 churn, AVG(MonthlyCharges) arpu,
  SUM(CASE WHEN Churn='Yes' THEN MonthlyCharges ELSE 0 END) lost FROM customers""").iloc[0]
a, b, c, d = st.columns(4)
a.metric("Customers", f"{int(kpi.n):,}")
b.metric("Churn rate", f"{kpi.churn:.1f}%")
c.metric("Avg monthly revenue/user", f"${kpi.arpu:.2f}")
d.metric("Monthly revenue lost", f"${kpi.lost:,.0f}")

col = st.selectbox("Churn rate by", ["Contract", "InternetService", "PaymentMethod", "TechSupport"])
st.bar_chart(query(f"SELECT {col}, AVG(Churn='Yes')*100 AS churn_pct FROM customers GROUP BY {col}"),
             x=col, y="churn_pct")

st.subheader("Predict churn risk")
data = query("SELECT * FROM customers").drop(columns=["customerID", "Churn"])
row = data.mode().iloc[0].to_dict()
for name in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]:
    row[name] = st.selectbox(name, sorted(data[name].unique()))
row["tenure"] = st.slider("Tenure (months)", 0, 72, 12)
row["MonthlyCharges"] = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0)
row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
model = joblib.load("model.joblib")
st.metric("Churn probability", f"{model.predict_proba(pd.DataFrame([row]))[0, 1]:.0%}")
st.caption("Fields not shown above are set to the most common value in the data.")
