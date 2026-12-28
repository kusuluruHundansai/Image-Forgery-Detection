import pandas as pd

df = pd.read_csv("test.csv")

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 5 ROWS:")
print(df.head())