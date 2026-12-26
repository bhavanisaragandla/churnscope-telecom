"""Run once on your PC: creates data.csv.gz and model.txt for the app."""
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

raw = pd.read_csv("telecom_churn_data.csv")
scored = pd.read_csv("churn_scores_and_flags.csv")
assert (raw["age"] == scored["age"]).all(), "CSV row order differs"

# Small app file: scores + customer_id (no pincode)
cols = ["telecom_partner", "gender", "age", "state", "city", "churn",
        "tenure_days", "Churn_Risk_Score", "Risk_Level", "CHURN-FLAG"]
out = scored[cols].copy()
out.insert(0, "customer_id", raw["customer_id"])
out.to_csv("data.csv.gz", index=False)

# Same LightGBM settings and split as the notebook
cats = ["telecom_partner", "gender", "state", "city"]
X = pd.get_dummies(scored[cats + ["age", "num_dependents", "estimated_salary",
                                  "calls_made", "sms_sent", "data_used", "tenure_days"]],
                   columns=cats, drop_first=True, dtype=int)
y = scored["churn"]
X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model = LGBMClassifier(n_estimators=300, learning_rate=0.05, is_unbalance=True,
                       random_state=42, verbose=-1).fit(X_tr, y_tr)
model.booster_.save_model("model.txt")
print("Created data.csv.gz and model.txt")
