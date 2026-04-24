
import pandas as pd
import numpy as np
import re


df = pd.read_csv("fake reviews dataset.csv")
print("Original columns:", df.columns.tolist())
print("Shape:", df.shape)


# Standardise column names

df.rename(columns={"text_": "review"}, inplace=True)   # dataset uses 'text_'

# Label: CG = Computer Generated (Fake=1), OR = Original (Real=0)
df["label"] = df["label"].map({"CG": 1, "OR": 0})

# Drop rows with missing review / label
df.dropna(subset=["review", "label"], inplace=True)
df["review"] = df["review"].astype(str).str.strip()
df = df[df["review"].str.len() > 10]


df["rating"] = df["rating"].fillna(3.0)
df["category"] = df["category"].fillna("unknown")

# Simulate user features 
np.random.seed(42)
df["verified"]     = np.random.randint(0, 2,   len(df))
df["review_count"] = np.random.randint(1, 200, len(df))
df["account_age"]  = np.random.randint(1, 730, len(df))


df = df[["review", "label", "rating", "category", "verified", "review_count", "account_age"]]
df.to_csv("dataset.csv", index=False)

print(f"✅ Dataset ready  |  rows: {len(df)}  |  fake: {df['label'].sum()}  |  real: {(df['label']==0).sum()}")
