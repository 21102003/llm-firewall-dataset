import pandas as pd
from datasets import load_dataset
import kagglehub
import os

print("=== DEEPSET PROMPT INJECTIONS ===")
ds1 = load_dataset("deepset/prompt-injections")
df1 = ds1["train"].to_pandas()
print("Columns:", df1.columns.tolist())
print("Label distribution:")
print(df1["label"].value_counts())
print("\nSample rows:")
print(df1[["text", "label"]].head(10))

print("\n\n=== PROMPT INJECTION MALIGNANT ===")
path2 = kagglehub.dataset_download("marycamilainfo/prompt-injection-malignant")
csv_files = [f for f in os.listdir(path2) if f.endswith('.csv')]
df2 = pd.read_csv(f"{path2}/{csv_files[0]}")
print("Columns:", df2.columns.tolist())
if 'category' in df2.columns:
    print("Category distribution:")
    print(df2['category'].value_counts())
print("\nSample rows:")
print(df2.head(10))

print("\n\n=== JAILBREAKTRACER ===")
path4 = kagglehub.dataset_download("faiyazabdullah/jailbreaktracer-corpus")
csv_files4 = []
for root, dirs, files in os.walk(path4):
    for file in files:
        if file.endswith('.csv'):
            csv_files4.append(os.path.join(root, file))
df4 = pd.read_csv(csv_files4[0])
print("Columns:", df4.columns.tolist())
print("Label distribution:")
print(df4["label"].value_counts())
print("\nSample rows:")
print(df4[["content", "label"]].head(10))
