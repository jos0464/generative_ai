import pandas as pd
import random

quartiers = ['A', 'B', 'C', 'D']
data = []

for _ in range(100):
    quartier = random.choice(quartiers)
    surface = random.randint(40, 120)
    nb_pieces = random.randint(2, 6)
    annee_construction = random.randint(1970, 2023)
    prix = surface * 2000 + nb_pieces * 10000 + random.randint(-10000, 10000)  # simple formule pour simuler
    data.append([quartier, surface, nb_pieces, annee_construction, prix])

df = pd.DataFrame(data, columns=['quartier', 'surface', 'nb_pieces', 'annee_construction', 'prix'])
df.to_csv('maisons_100.csv', index=False)
print("CSV généré : maisons_100.csv")
