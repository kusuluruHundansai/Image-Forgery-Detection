import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("grouped_dataset.csv")

# First split: reserve 15% for testing
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split1.split(df, groups=df["group_id"])
)

train_val = df.iloc[train_val_idx].copy()
test = df.iloc[test_idx].copy()

# Second split: reserve 15% of total data for validation
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15 / 0.85,
    random_state=42
)

train_idx, val_idx = next(
    split2.split(train_val, groups=train_val["group_id"])
)

train = train_val.iloc[train_idx].copy()
val = train_val.iloc[val_idx].copy()

# Save split datasets
train.to_csv("train.csv", index=False)
val.to_csv("validation.csv", index=False)
test.to_csv("test.csv", index=False)

# Display results
print("========== DATASET SPLIT ==========")

for name, data in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(f"\n{name}")
    print("Images:", len(data))
    print("Groups:", data["group_id"].nunique())
    print("Class distribution:")
    print(data["label"].value_counts().sort_index())

# Check group leakage
train_groups = set(train["group_id"])
val_groups = set(val["group_id"])
test_groups = set(test["group_id"])

print("\n========== LEAKAGE CHECK ==========")

print("Train-Val overlap:", len(train_groups & val_groups))
print("Train-Test overlap:", len(train_groups & test_groups))
print("Val-Test overlap:", len(val_groups & test_groups))

print("\nSplit files saved successfully.")