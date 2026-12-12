"""Example project training script (analysed statically by the auditor, never executed).

It shuffles time-ordered data when splitting, which mixes future rows into training.
"""
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("aqi.csv", parse_dates=["date"])
X = df[["temp_c", "humidity", "wind_kmh"]]
y = df["aqi"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=True, random_state=42)
model = LinearRegression().fit(X_train, y_train)
