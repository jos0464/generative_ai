import pandas as pd
import numpy as np
import joblib
import os

# --- Chemins ---
encoders_path = r"C:\Users\josep\PycharmProjects\GenerativeAI\media\encoders\9_cent_maison_Netoyer_encoders.pkl"
expected_columns_path = r"C:\Users\josep\PycharmProjects\GenerativeAI\media\encoders\9_cent_maison_Netoyer_expected_columns.pkl"
output_csv = r"C:\Users\josep\PycharmProjects\GenerativeAI\media\datasets\test_maison_compatible.csv"

# --- Vérifier que les fichiers existent ---
if not os.path.exists(expected_columns_path):
    raise FileNotFoundError(f"Le fichier expected_columns.pkl est manquant : {expected_columns_path}")

# Charger les colonnes attendues
expected_columns = joblib.load(expected_columns_path)

# Nombre d’exemples à générer
n_samples = 10

# Générer un DataFrame vide
df_test = pd.DataFrame(columns=expected_columns)

# Remplir aléatoirement chaque colonne
for col in expected_columns:
    if 'quartier_' in col:
        df_test[col] = np.random.randint(0, 2, n_samples)  # colonnes binaires
    elif col in ['surface', 'nb_pieces', 'annee_construction']:
        if col == 'surface':
            df_test[col] = np.random.randint(40, 180, n_samples)
        elif col == 'nb_pieces':
            df_test[col] = np.random.randint(1, 10, n_samples)
        elif col == 'annee_construction':
            df_test[col] = np.random.randint(1950, 2025, n_samples)
    else:
        df_test[col] = 0  # remplir les colonnes manquantes par 0

# Sauvegarder le CSV
df_test.to_csv(output_csv, index=False)
print(f"CSV de test généré : {output_csv}")
print(df_test)
