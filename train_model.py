import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("stroke.csv")

# Drop ID column
df = df.drop("id", axis=1)

# Handle missing BMI values
df["bmi"].fillna(df["bmi"].mean(), inplace=True)

# Encode categorical columns
df["gender"] = df["gender"].map({"Female":0, "Male":1, "Other":2})
df["ever_married"] = df["ever_married"].map({"No":0, "Yes":1})
df["Residence_type"] = df["Residence_type"].map({"Rural":0, "Urban":1})
df["work_type"] = df["work_type"].map({
    "Private":0,
    "Self-employed":1,
    "Govt_job":2,
    "children":3,
    "Never_worked":4
})
df["smoking_status"] = df["smoking_status"].map({
    "never smoked":0,
    "formerly smoked":1,
    "smokes":2,
    "Unknown":3
})

# Features and target
X = df.drop("stroke", axis=1)
y = df["stroke"]

# Handle imbalance using SMOTE
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X, y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model and scaler
pickle.dump(model, open("strokenew.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model and scaler saved successfully.")