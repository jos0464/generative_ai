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
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score, classification_report
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsClassifier
import os
import joblib
import time

# ----------------------------
# Paramètres par défaut pour Grid/Random Search
# ----------------------------
# ----------------------------
# Paramètres par défaut pour Grid/Random Search
# ----------------------------
DEFAULT_PARAM_GRIDS = {
    "linear_regression": {},
    "ridge": {"model__alpha": [0.1, 1.0, 10.0], "model__solver": ["auto", "svd", "cholesky", "lsqr"]},
    "random_forest": {"model__n_estimators": [50,100,200], "model__max_depth":[None,5,10], "model__min_samples_split":[2,5]},
    "logistic_regression": {"model__C":[0.01,0.1,1,10], "model__penalty":["l2"], "model__solver":["lbfgs"]},
    "svm": {"model__C":[0.1,1,10], "model__kernel":["linear","rbf"]},
    "knn": {"model__n_neighbors":[3,5,7], "model__weights":["uniform","distance"]},
    "gradient_boosting": {"model__n_estimators":[50,100,200], "model__learning_rate":[0.01,0.1,0.2], "model__max_depth":[3,5,7]},
    "svr": {"model__C":[0.1,1,10], "model__kernel":["linear","rbf"]}
}

# =======================
# Build Preprocessor corrigé
# =======================
def build_preprocessor(df, feature_cols):
    numeric_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_features = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]

    # Pipeline numérique
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Pipeline catégoriel
    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    # ColumnTransformer
    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    return preprocessor



# =======================
# 2. MODELES DISPONIBLES
# =======================
def get_available_models(task_type="regression"):
    if task_type == "regression":
        return {
            "linear_regression": LinearRegression(),
            "ridge": Ridge(),
            "random_forest": RandomForestRegressor(),
            "gradient_boosting": GradientBoostingRegressor(),
            "svr": SVR()
        }
    elif task_type == "classification":
        return {
            "logistic_regression": LogisticRegression(max_iter=200),
            "random_forest": RandomForestClassifier(),
            "gradient_boosting": GradientBoostingClassifier(),
            "svm": SVC(),
            "knn": KNeighborsClassifier()
        }
    else:
        raise ValueError("task_type doit être 'regression' ou 'classification'")

# =======================
# 3. PIPELINE COMPLET
# =======================
def build_pipeline(model, preprocessor):
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

# =======================
# 4. GRID/RANDOM SEARCH
# =======================
def run_hypersearch(pipeline, param_grid, X_train, y_train, search_type='none', cv=3, n_iter=20, n_jobs=-1):
    if search_type not in ['grid', 'random']:
        pipeline.fit(X_train, y_train)
        return pipeline, None, {}

    if param_grid is None:
        param_grid = {}

    if search_type == 'grid':
        search = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, n_jobs=n_jobs, verbose=1)
    else:  # random
        search = RandomizedSearchCV(pipeline, param_distributions=param_grid, n_iter=n_iter, cv=cv, n_jobs=n_jobs, verbose=1)

    search.fit(X_train, y_train)
    best_pipeline = search.best_estimator_
    best_params = search.best_params_
    return best_pipeline, search, best_params

# =======================
# 5. TRAIN/TEST SPLIT
# =======================
def split_dataset(df, target_col, test_size=0.2):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=42)

# =======================
# 6. ENTRAÎNEMENT
# =======================
def train_model(pipeline, X_train, y_train):
    pipeline.fit(X_train, y_train)
    return pipeline

# =======================
# 7. EVALUATION
# =======================
def evaluate_pipeline(pipeline, X_test, y_test, task="regression"):
    """
    Évalue un pipeline ML.
    - Pour la régression : calcule r2, mse, mae
    - Pour la classification : accuracy et classification report
    """

    model = pipeline.named_steps['model']

    # Prediction
    try:
        y_pred = model.predict(X_test)
    except Exception as e:
        print("Erreur lors de la prédiction :", e)
        return {"r2": 0.0, "mse": 0.0, "mae": 0.0} if task == "regression" else {"accuracy": 0.0}

    if task == "regression":
        # Assurer que y_test et y_pred sont numériques
        y_test_numeric = pd.to_numeric(y_test, errors='coerce')
        y_pred_numeric = pd.to_numeric(y_pred, errors='coerce')

        # Supprimer les NaN
        mask = y_test_numeric.notna() & pd.Series(y_pred_numeric).notna()
        y_test_clean = y_test_numeric[mask]
        y_pred_clean = pd.Series(y_pred_numeric)[mask]

        # Calcul metrics
        r2 = r2_score(y_test_clean, y_pred_clean) if len(y_test_clean) > 0 else 0.0
        mse = mean_squared_error(y_test_clean, y_pred_clean) if len(y_test_clean) > 0 else 0.0
        mae = mean_absolute_error(y_test_clean, y_pred_clean) if len(y_test_clean) > 0 else 0.0

        return {"r2": r2, "mse": mse, "mae": mae}

    else:  # classification
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred)
        }


# =======================
# 8. SAUVEGARDE
# =======================
def save_pipeline(pipeline, save_dir, dataset, model_type="model"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = int(time.time())
    filename = f"{model_type}_{dataset.id}_{timestamp}.pkl"
    path = os.path.join(save_dir, filename)
    joblib.dump(pipeline, path)
    return path, filename
