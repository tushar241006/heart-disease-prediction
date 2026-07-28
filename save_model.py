import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Load Dataset
df = pd.read_csv("heart.csv")

# Convert categorical columns
df = pd.get_dummies(df, drop_first=True)

# Features and Target
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Scale
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model and scaler
joblib.dump(model, "heart_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Save feature names
joblib.dump(X.columns.tolist(), "features.pkl")

print("Model Saved Successfully!")