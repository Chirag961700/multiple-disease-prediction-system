from ucimlrepo import fetch_ucirepo

# Fetch UCI Heart Disease dataset
heart_disease = fetch_ucirepo(id=45)

# Get features and target
X = heart_disease.data.features
y = heart_disease.data.targets

# Combine them into one dataframe
data = X.copy()
data["target"] = y["num"]

# Save as CSV
data.to_csv("data/heart.csv", index=False)

print("Heart disease dataset downloaded successfully!")
print("Dataset shape:", data.shape)
print("\nColumns:")
print(data.columns.tolist())
print("\nFirst 5 rows:")
print(data.head())