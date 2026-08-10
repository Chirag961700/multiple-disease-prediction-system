from ucimlrepo import fetch_ucirepo

# Fetch UCI Indian Liver Patient Dataset
liver = fetch_ucirepo(id=225)

# Get features and target
X = liver.data.features
y = liver.data.targets

# Combine features and target
data = X.copy()
data["Selector"] = y["Selector"]

# Save dataset
data.to_csv("data/liver.csv", index=False)

print("Liver disease dataset downloaded successfully!")
print("Dataset shape:", data.shape)

print("\nColumns:")
print(data.columns.tolist())

print("\nFirst 5 rows:")
print(data.head())