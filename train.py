"""Load data into SQLite, compare models, save the best one."""
import sqlite3, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
with sqlite3.connect("churn.db") as con:
    df.to_sql("customers", con, if_exists="replace", index=False)

X = df.drop(columns=["customerID", "Churn"])
y = (df["Churn"] == "Yes").astype(int)
num = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in X.columns if c not in num]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def pipe(model):
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("prep", prep), ("model", model)])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
cv = {n: cross_val_score(pipe(m), Xtr, ytr, cv=5, scoring="roc_auc").mean() for n, m in models.items()}
best = max(cv, key=cv.get)
model = pipe(models[best]).fit(Xtr, ytr)
pred, prob = model.predict(Xte), model.predict_proba(Xte)[:, 1]
print("CV ROC-AUC:", {n: round(v, 3) for n, v in cv.items()})
print(f"Best: {best} | accuracy {accuracy_score(yte, pred):.3f} precision {precision_score(yte, pred):.3f} "
      f"recall {recall_score(yte, pred):.3f} roc_auc {roc_auc_score(yte, prob):.3f}")
joblib.dump(model, "model.joblib")
