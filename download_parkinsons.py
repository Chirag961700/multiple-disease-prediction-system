from ucimlrepo import fetch_ucirepo

# Fetch UCI Parkinson's dataset
parkinsons = fetch_ucirepo(id=174)

# Get features and target
X = parkinsons.data.features
y = parkinsons.data.targets

# Combine features and target
data = X.copy()
data["status"] = y["status"]

# Save dataset
data.to_csv("data/parkinsons.csv", index=False)

print("Parkinson's dataset downloaded successfully!")
print("Dataset shape:", data.shape)

print("\nColumns:")
print(data.columns.tolist())

print("\nFirst 5 rows:")
print(data.head())