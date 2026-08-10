import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load built-in dataset
dataset = load_breast_cancer()

# Create DataFrame
data = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

# Add target column
data["target"] = dataset.target

# Save dataset
data.to_csv("data/breast_cancer.csv", index=False)

print("Breast cancer dataset saved successfully!")
print("Shape:", data.shape)
print("Location: data/breast_cancer.csv")