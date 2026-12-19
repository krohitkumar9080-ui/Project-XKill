import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

df = pd.read_csv("dataset/WA_Fn-UseC_-HR-Employee-Attrition.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df['Attrition'].value_counts())

sns.countplot(x='Attrition', data=df)
plt.title("Employee Attrition")
plt.show()

df = df.drop(columns=['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'])

X = df.drop('Attrition', axis=1)
y = df['Attrition'].map({'Yes': 1, 'No': 0})

X = pd.get_dummies(X, drop_first=True, dtype=int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

lr = LogisticRegression(class_weight='balanced', max_iter=1000)
knn = KNeighborsClassifier(n_neighbors=5)

models = {
    "Logistic Regression": lr,
    "KNN": knn
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_val)

    print("\n", name)
    print("Accuracy:", accuracy_score(y_val, pred))
    print("Precision:", precision_score(y_val, pred))
    print("Recall:", recall_score(y_val, pred))
    print("F1 Score:", f1_score(y_val, pred))
    print("Confusion Matrix:\n", confusion_matrix(y_val, pred))
    print(classification_report(y_val, pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, pred),
        "Precision": precision_score(y_val, pred),
        "Recall": recall_score(y_val, pred),
        "F1 Score": f1_score(y_val, pred)
    })

    sns.heatmap(confusion_matrix(y_val, pred), annot=True, fmt='d', cmap='Blues')
    plt.title(name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

comparison = pd.DataFrame(results)
print("\nMODEL COMPARISON")
print(comparison)

best_name = comparison.loc[comparison['Recall'].idxmax(), 'Model']
best_model = models[best_name]

test_pred = best_model.predict(X_test)

print("\nFINAL TEST RESULT")
print("Best Model:", best_name)
print("Accuracy:", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred))
print("Recall:", recall_score(y_test, test_pred))
print("F1 Score:", f1_score(y_test, test_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, test_pred))
print(classification_report(y_test, test_pred))