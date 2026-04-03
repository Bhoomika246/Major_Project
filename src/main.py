from data_preprocessing import load_data, preprocess
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import os

# Load and preprocess data
df = load_data("data/raw/toddlers.csv")
df = preprocess(df)

print(f"Dataset shape after preprocessing: {df.shape}")

# Split features and target
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Normal model
print("\nTraining Normal Model...")
normal_model = LogisticRegression(max_iter=1000, random_state=42)
normal_model.fit(X_train, y_train)
y_pred_normal = normal_model.predict(X_test)

normal_metrics = {
    'accuracy': accuracy_score(y_test, y_pred_normal),
    'precision': precision_score(y_test, y_pred_normal),
    'recall': recall_score(y_test, y_pred_normal),
    'f1': f1_score(y_test, y_pred_normal)
}
print("Normal Model Metrics:", normal_metrics)

# SMOTE model
print("\nTraining SMOTE Model...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

smote_model = LogisticRegression(max_iter=1000, random_state=42)
smote_model.fit(X_train_smote, y_train_smote)
y_pred_smote = smote_model.predict(X_test)

smote_metrics = {
    'accuracy': accuracy_score(y_test, y_pred_smote),
    'precision': precision_score(y_test, y_pred_smote),
    'recall': recall_score(y_test, y_pred_smote),
    'f1': f1_score(y_test, y_pred_smote)
}
print("SMOTE Model Metrics:", smote_metrics)

# Save models
os.makedirs("../models", exist_ok=True)
joblib.dump(normal_model, "../models/normal_model.pkl")
joblib.dump(smote_model, "../models/smote_model.pkl")
print("Models saved to models/")

# Save metrics
os.makedirs("../results", exist_ok=True)
metrics_text = f"""
Pipeline Results:
=================
Normal Model:
{normal_metrics}

SMOTE Model:
{smote_metrics}
"""
with open("../results/metrics.txt", "w") as f:
    f.write(metrics_text)
print("Metrics saved to results/metrics.txt")
