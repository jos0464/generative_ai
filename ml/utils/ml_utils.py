"""
Outils Machine Learning pour Django : preprocessing, choix modèles, pipelines et entraînement.
"""

# =======================
# IMPORTS
# =======================
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import os
import joblib
import time


# ml_utils.py

DEFAULT_PARAM_GRIDS = {
    "linear_regression": {
        # peu de params à tuner pour LinearRegression
    },
    "random_forest": {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5]
    },
    "logistic_regression": {
        "model__C": [0.01, 0.1, 1, 10],
        "model__penalty": ["l2"],
        "model__solver": ["lbfgs"]
    },
    "random_forest": {  # classification
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5]
    }
}

# =======================
# 1. PREPROCESSOR
# =======================
def build_preprocessor(df, feature_cols):
    """
    Construit automatiquement un ColumnTransformer basé sur les colonnes
    numériques et catégorielles détectées dans df.
    """
    categorical = df[feature_cols].select_dtypes(include=['object', 'category']).columns
    numeric = df[feature_cols].select_dtypes(include=['number']).columns

    numeric_transformer = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric),
            ("cat", categorical_transformer, categorical)
        ]
    )

    return preprocessor


# =======================
# 2. MODELES DISPONIBLES
# =======================
def get_available_models(task_type="regression"):
    """
    Retourne un dictionnaire de modèles ML disponibles selon la tâche.
    """
    if task_type == "regression":
        return {
            "linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor()
        }
    elif task_type == "classification":
        return {
            "logistic_regression": LogisticRegression(max_iter=200),
            "random_forest": RandomForestClassifier()
        }
    else:
        raise ValueError("task_type doit être 'regression' ou 'classification'")



# =======================
# 3. PIPELINE COMPLET
# =======================
def build_pipeline(model, preprocessor):
    """
    Combine preprocessing + modèle dans un pipeline sklearn complet.
    """
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# =======================
# 4. GRIDSEARCH TUNING
# =======================
def tune_hyperparameters(pipeline, param_grid, X_train, y_train, cv=3):
    """
    Lance une recherche GridSearchCV pour trouver les meilleurs hyperparamètres.
    """
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        n_jobs=-1,
        verbose=1
    )
    grid.fit(X_train, y_train)
    return grid


# =======================
# 5. ENTRAÎNEMENT STANDARD
# =======================
def train_model(pipeline, X_train, y_train):
    """
    Entraîne le pipeline complet (préprocessing + modèle).
    """
    pipeline.fit(X_train, y_train)
    return pipeline


# =======================
# 6. EVALUATION
# =======================
def evaluate_model(model, X_test, y_test, task_type="regression"):
    """
    Évalue le modèle et retourne les métriques.
    """
    predictions = model.predict(X_test)

    if task_type == "regression":
        return {
            "r2": r2_score(y_test, predictions),
            "mae": mean_absolute_error(y_test, predictions)
        }

    elif task_type == "classification":
        return {
            "accuracy": accuracy_score(y_test, predictions)
        }

    else:
        raise ValueError("task_type doit être 'regression' ou 'classification'")


# =======================
# 7. TRAIN/TEST SPLIT PRATIQUE
# =======================
def split_dataset(df, target_col, test_size=0.2):
    """
    Split automatiquement X et y.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(X, y, test_size=test_size, random_state=42)



def run_hypersearch(pipeline, param_grid, X_train, y_train, search_type='none', cv=3, n_iter=20, n_jobs=-1):
    """
    Lance GridSearchCV ou RandomizedSearchCV sur le pipeline selon search_type.
    Retourne : trained_pipeline, search_obj, best_params
    """
    if search_type not in ['grid', 'random']:
        # Pas de recherche, juste entraînement
        pipeline.fit(X_train, y_train)
        return pipeline, None, {}

    if param_grid is None:
        param_grid = {}  # sécurité

    if search_type == 'grid':
        search = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, n_jobs=n_jobs, verbose=1)
    elif search_type == 'random':
        search = RandomizedSearchCV(pipeline, param_distributions=param_grid, n_iter=n_iter, cv=cv, n_jobs=n_jobs, verbose=1)

    search.fit(X_train, y_train)
    best_pipeline = search.best_estimator_
    best_params = search.best_params_
    return best_pipeline, search, best_params


def evaluate_pipeline(pipeline, X_test, y_test, task="regression"):
    """
    Évalue un pipeline complet et retourne les métriques.
    """
    # Le modèle final est toujours à pipeline.named_steps['model']
    model = pipeline.named_steps['model']

    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, accuracy_score, classification_report

    y_pred = model.predict(X_test)

    if task == "regression":
        return {
            "r2": r2_score(y_test, y_pred),
            "mse": mean_squared_error(y_test, y_pred),
            "mae": mean_absolute_error(y_test, y_pred)
        }
    else:  # classification
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred)
        }

def save_pipeline(pipeline, save_dir, dataset, model_type="model"):
    """
    Sauvegarde le pipeline complet dans un fichier .pkl et retourne le chemin complet et le nom.
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = int(time.time())
    filename = f"{model_type}_{dataset.id}_{timestamp}.pkl"
    path = os.path.join(save_dir, filename)
    joblib.dump(pipeline, path)
    return path, filename
