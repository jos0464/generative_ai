import seaborn as sns
import pandas as pd

# Charger le dataset Iris
df = sns.load_dataset("iris")

# Sauvegarder en CSV sur ton PC
df.to_csv(r"C:\Users\josep\Downloads\iris.csv", index=False)

print("iris.csv a été téléchargé dans Downloads !")
