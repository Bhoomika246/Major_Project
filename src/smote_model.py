import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from imblearn.over_sampling import SMOTE

data = pd.read_csv(r"D:\MAJOR PROJECT\PROJECT\SMOTE\data\raw\toddlers.csv")

data['Sex'] = data['Sex'].map({'m': 1, 'f': 0})
data['Jaundice'] = data['Jaundice'].map({'yes': 1, 'no': 0})
data['Family_ASD'] = data['Family_ASD'].map({'yes': 1, 'no': 0})
data['Class'] = data['Class'].map({'YES': 1, 'NO': 0})

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print("Before removing duplicates:", len(data))
data = data.drop_duplicates()
print("After removing duplicates:", len(data))

print("\nBefore SMOTE:\n", y_train.value_counts())
print("After SMOTE:\n", pd.Series(y_train_smote).value_counts())

model = LogisticRegression(max_iter=1000)
model.fit(X_train_smote, y_train_smote)

y_pred = model.predict(X_test)

print("\nSMOTE Model Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))