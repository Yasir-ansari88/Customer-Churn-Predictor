import numpy as np
import pandas as pd
import joblib
import sklearn
 
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, r2_score

churn_df = pd.read_csv("Telco-Customer-Churn.csv")
churn_df["TotalCharges"] = pd.to_numeric(churn_df["TotalCharges"], errors="coerce").fillna(0)
churn_df["Churn"] = churn_df["Churn"].map({"Yes": 1, "No": 0})
churn_df = churn_df.drop(columns=["customerID"])
 
numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_features = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
                         "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                         "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
                         "PaperlessBilling", "PaymentMethod"]

X = churn_df[numeric_features + categorical_features]
y = churn_df["Churn"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

churn_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")),
])

churn_pipeline.fit(X_train, y_train)
churn_auc = roc_auc_score(y_test, churn_pipeline.predict_proba(X_test)[:, 1])
print(f"Churn model ROC-AUC on test set: {churn_auc:.3f}")
 
joblib.dump(churn_pipeline, "churn_model.pkl")
churn_form_reference = {col: sorted(X[col].dropna().unique().tolist()) for col in categorical_features}
churn_form_reference["tenure_max"] = int(X["tenure"].max())
churn_form_reference["MonthlyCharges_max"] = float(X["MonthlyCharges"].max())
churn_form_reference["TotalCharges_max"] = float(X["TotalCharges"].max())
joblib.dump(churn_form_reference, "churn_form_reference.pkl")
print("Saved churn_model.pkl\n")

