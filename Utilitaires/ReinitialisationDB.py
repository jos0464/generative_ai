import sys
import os
import django

# 🔹 Ajouter le chemin vers le dossier contenant manage.py
sys.path.append(r"C:\Users\josep\PycharmProjects\GenerativeAI")

# 🔹 Définir le module settings exact (changer si ton dossier s'appelle différemment)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "generativeai.settings")

# 🔹 Initialiser Django
django.setup()

# 🔹 Importer les modèles
from django.db import connection
from ml.models import Dataset

# Réinitialiser les IDs à partir de 1
with connection.cursor() as cursor:
    cursor.execute("DELETE FROM ml_dataset")  # supprime toutes les lignes
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='ml_dataset'")  # reset auto-increment

print("Table Dataset vidée et auto-increment réinitialisé à 1.")
