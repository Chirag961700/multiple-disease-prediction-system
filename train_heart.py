import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("data/heart.csv")

print("=" * 50)
print("HEART DISEASE PREDICTION")
print("=" * 50)

print("\nDataset shape:", data.shape)
print("\nColumns:")
print(data.columns.tolist())


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = data.drop("target", axis=1)
y = data["target"]


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

X = X.fillna(X.median())


# ==========================================
# 4. CONVERT TARGET TO BINARY
# ==========================================

# 0 = No heart disease
# 1,2,3,4 = Heart disease

y = (y > 0).astype(int)


# ==========================================
# 5. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 7. CREATE MACHINE LEARNING MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=5
    )
}


# ==========================================
# 8. TRAIN AND EVALUATE
# ==========================================

results = {}

for name, model in models.items():

    print("\n" + "-" * 50)
    print(name)
    print("-" * 50)

    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    predictions = model.predict(X_test_scaled)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))


# ==========================================
# 9. FIND BEST MODEL
# ==========================================

best_model_name = max(results, key=results.get)
best_accuracy = results[best_model_name]

print("\n" + "=" * 50)
print("FINAL RESULT")
print("=" * 50)

print(f"Best Model: {best_model_name}")
print(f"Best Accuracy: {best_accuracy * 100:.2f}%")


# ==========================================
# 10. SAVE BEST MODEL
# ==========================================

best_model = models[best_model_name]

best_model.fit(X_train_scaled, y_train)

joblib.dump(best_model, "models/heart_model.pkl")
joblib.dump(scaler, "models/heart_scaler.pkl")

print("\nModel saved successfully!")
print("models/heart_model.pkl")

print("\nScaler saved successfully!")
print("models/heart_scaler.pkl")