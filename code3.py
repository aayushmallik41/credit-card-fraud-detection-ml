# Fast + Full Feature Credit Card Fraud Detection

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, roc_curve, auc

from imblearn.over_sampling import SMOTE

# -------------------------------
# Load Dataset
# -------------------------------

data = pd.read_csv("creditcard.csv")

# -------------------------------
# SPEED OPTIMIZATION
# -------------------------------

fraud = data[data['Class'] == 1]
normal = data[data['Class'] == 0].sample(n=20000, random_state=42)

data = pd.concat([fraud, normal])

# -------------------------------
# Visualization (Class Distribution)
# -------------------------------

plt.figure()
sns.countplot(x='Class', data=data)
plt.title("Fraud vs Normal Transactions")
plt.show()

# -------------------------------
# Preprocessing
# -------------------------------

scaler = StandardScaler()
data['Amount'] = scaler.fit_transform(data[['Amount']])
data = data.drop(['Time'], axis=1)

X = data.drop('Class', axis=1)
y = data['Class']

# -------------------------------
# Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# SMOTE
# -------------------------------

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# -------------------------------
# Models
# -------------------------------

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "SVC": SVC(probability=True),   # keep for ROC
    "Decision Tree": DecisionTreeClassifier()
}

results = {}

# -------------------------------
# Training + Evaluation
# -------------------------------

for name, model in models.items():

    print("\nModel:", name)

    model.fit(X_train_resampled, y_train_resampled)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

# -------------------------------
# Accuracy Comparison Graph
# -------------------------------

plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

# -------------------------------
# ROC Curve (Using SVC)
# -------------------------------

svc_model = models["SVC"]

y_prob = svc_model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1],'r--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# -------------------------------
# Feature Importance (Decision Tree)
# -------------------------------

dt_model = models["Decision Tree"]

importance = dt_model.feature_importances_

features = X.columns

indices = np.argsort(importance)[-10:]

plt.figure()
plt.barh(range(len(indices)), importance[indices])
plt.yticks(range(len(indices)), features[indices])
plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.show()