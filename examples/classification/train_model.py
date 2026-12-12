"""Example project training script (analysed statically by the auditor, never executed).

It contains a deliberate preprocessing leak: the scaler is fit on the full dataset
before the train/test split, so test-set statistics leak into training.
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("churn.csv")
X = df[["tenure_months", "monthly_spend", "support_tickets", "post_churn_fee"]]
y = df["churn"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # LEAK: fit on all rows before splitting

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25)
model = RandomForestClassifier(n_estimators=50).fit(X_train, y_train)
print(model.score(X_test, y_test))
