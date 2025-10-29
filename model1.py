# Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv(r"C:\Users\neethu\Downloads\Crop_recommendation.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Handle missing values
df = df.dropna()

# Identify features & Target
target_col = "label"
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols]
y = df[target_col]

# Encode categorical features
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])

# Encode target if categorical
if y.dtype == "object":
    le_target = LabelEncoder()
    y = le_target.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Naive Bayes Classifier
nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)

print("\n=== Naive Bayes Performance ===")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("Classification Report:\n", classification_report(y_test, y_pred_nb))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_nb))
new_sample = pd.DataFrame([[20, 82, 6, 202, "winter"]],
    columns=["temperature", "humidity", "ph", "water availability", "season"]
)

# Decision Tree Classifier
dt = DecisionTreeClassifier(random_state=42, max_depth=5) # You can adjust depth
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("\n=== Decision Tree Performance ===")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Classification Report:\n", classification_report(y_test, y_pred_dt))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))

# Visualize Decision Tree
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(25, 12)) # Bigger size so text is readable
plot_tree(
    dt,
    feature_names=feature_cols,
    class_names=le_target.classes_ if "le_target" in locals() else None,
    filled=True,
    fontsize=10
)
plt.show()

# Encode categorical column 'season'
new_sample["season"] = le.transform(new_sample["season"])

# Scale features using the same scaler fitted earlier
new_sample_scaled = scaler.transform(new_sample)

# Predict with Naive Bayes
pred_nb = nb.predict(new_sample_scaled)

# Predict with Decision Tree
pred_dt = dt.predict(new_sample_scaled)

# Decode predictions back to crop labels (if target was encoded)
if 'le_target' in locals():
    pred_nb_label = le_target.inverse_transform(pred_nb)[0]
    pred_dt_label = le_target.inverse_transform(pred_dt)[0]
else:
    pred_nb_label = pred_nb[0]
    pred_dt_label = pred_dt[0]

print("Naive Bayes Prediction:", pred_nb_label)
print("Decision Tree Prediction:", pred_dt_label)