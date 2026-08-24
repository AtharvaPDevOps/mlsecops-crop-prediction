import os
import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw/Crop_recommendation.csv")

# Separate features and target
X = df.drop("label", axis=1)
y = df["label"]

# Feature engineering: total soil nutrient content
X["total_nutrients"] = X["N"] + X["P"] + X["K"]

# Combine and save processed dataset
processed_df = X.copy()
processed_df["label"] = y

# Create processed data directory
os.makedirs("data/processed", exist_ok=True)

# Save processed dataset
processed_df.to_csv(
    "data/processed/processed_crop_data.csv",
    index=False
)

print("Preprocessing completed successfully.")
print("Processed dataset shape:", processed_df.shape)