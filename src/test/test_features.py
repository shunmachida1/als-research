import pandas as pd

df = pd.read_csv("data/processed/voc/balanced/combined_features.csv")

column = df["diagnosis"].value_counts()

print(column)
