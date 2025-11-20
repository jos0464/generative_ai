# ----------------------------
# Imports standard
# ----------------------------
import os
import io
import json
import time
import base64
import warnings

# ----------------------------
# Imports scientifiques / data
# ----------------------------
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# Imports Scikit-learn
# ----------------------------
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, classification_report
)
from sklearn.exceptions import DataConversionWarning
# =============================
# Imports Scikit-learn
# =============================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, accuracy_score, classification_report
from sklearn.exceptions import DataConversionWarning

# ----------------------------
# Imports Django
# ----------------------------
from django.shortcuts import render, redirect, get_object_or_404
from django.conf import settings
from django.contrib import messages

# ----------------------------
# Imports locaux
# ----------------------------
from .models import Dataset
from .forms import DatasetForm, TrainModelForm, CSVUploadForm
from . import ml_utils

# ----------------------------
# Ignorer warnings non critiques
# ----------------------------
warnings.filterwarnings(action='ignore', category=DataConversionWarning)


# ----------------------------
# Fonctions utilitaires
# ----------------------------
def save_encoders(dataset, encoders):
    encoders_dir = os.path.join(settings.MEDIA_ROOT, 'encoders')
    os.makedirs(encoders_dir, exist_ok=True)
    filename = f"{dataset.id}_{dataset.name.replace(' ', '_')}_encoders.pkl"
    path = os.path.join(encoders_dir, filename)
    joblib.dump(encoders, path)
    dataset.encoders_pickle_path = path
    dataset.save()
    return path

def encode_dataframe(X, encoders, expected_columns=None):
    """
    Applique les encoders sauvegardés et assure que toutes les colonnes
    attendues sont présentes et dans le bon ordre.
    """
    for col, encoder in encoders.items():
        if col in X.columns:
            transformed = encoder.transform(X[[col]])
            cols_encoded = [f"{col}_{cat}" for cat in encoder.categories_[0]]
            X = X.drop(columns=[col])
            X[cols_encoded] = transformed

    # Ajouter les colonnes manquantes si expected_columns est fourni
    if expected_columns:
        for col in expected_columns:
            if col not in X.columns:
                X[col] = 0  # remplir les colonnes manquantes
        # Réordonner les colonnes exactement comme à l'entraînement
        X = X[expected_columns]

    return X

def generate_plot(df, column='prediction', title='Histogramme'):
    fig = plt.figure(figsize=(6,4))
    df[column].hist()
    plt.title(title)
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return image_base64

# ----------------------------
# Vue d'entraînement du modèle

def train_model_view(request):
    dataset_id = request.GET.get('dataset_id') or request.POST.get('dataset_id')
    dataset = get_object_or_404(Dataset, id=dataset_id)

    # Charger le CSV
    df = pd.read_csv(dataset.file.path)
    dataset_columns = df.columns.tolist()

    if request.method == 'POST':
        form = TrainModelForm(request.POST, dataset=dataset)
        if form.is_valid():
            target_col = form.cleaned_data['target_column']
            feature_cols = form.cleaned_data['feature_columns'] or [c for c in df.columns if c != target_col]
            algorithm = form.cleaned_data['algorithm']
            save_model_choice = form.cleaned_data.get('save_model', False)

            # Séparer X et y
            X = df[feature_cols].copy()
            y = df[target_col]

            # Forcer les colonnes catégorielles en string
            for col in X.select_dtypes(include=['object']).columns:
                X[col] = X[col].astype(str)

            # Détecter type de tâche
            task = 'regression' if pd.api.types.is_numeric_dtype(y) else 'classification'

            # Préprocessing
            numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
            categorical_features = X.select_dtypes(include=['object']).columns.tolist()

            preprocessor = ColumnTransformer([
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
            ])

            # Définition des modèles
            regression_models = {
                'linear_regression': LinearRegression(),
                'ridge': Ridge(),
                'random_forest': RandomForestRegressor(),
                'gradient_boosting': GradientBoostingRegressor(),
                'svr': SVR()
            }

            classification_models = {
                'logistic_regression': LogisticRegression(max_iter=200),
                'random_forest': RandomForestClassifier(),
                'gradient_boosting': GradientBoostingClassifier(),
                'svm': SVC(),
                'knn': KNeighborsClassifier()
            }

            models = regression_models if task == 'regression' else classification_models

            if algorithm not in models:
                messages.error(request, f"Modèle '{algorithm}' non supporté.")
                #return redirect("train_model", dataset_id=dataset.id)
                return redirect(f'/ml/train_model/?dataset_id={dataset.id}')

            model = models[algorithm]

            # Pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model)
            ])

            # Split train/test
            stratify_y = y if (task == 'classification' and y.nunique() > 1 and all(y.value_counts() >= 2)) else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=stratify_y
            )

            # Entraînement
            pipeline.fit(X_train, y_train)

            # Évaluation
            if task == 'regression':
                y_pred = pipeline.predict(X_test)
                r2 = r2_score(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                metrics = {'r2': r2, 'mse': mse, 'mae': mae}
                model_ok = r2 >= 0.5
            else:
                y_pred = pipeline.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred)
                metrics = {'accuracy': accuracy, 'report': report}
                model_ok = accuracy >= 0.5

            # Sauvegarde si demandé
            if save_model_choice:
                models_dir = os.path.join(settings.MEDIA_ROOT, 'models')
                os.makedirs(models_dir, exist_ok=True)
                model_filename = f"{dataset.id}_{algorithm}.joblib"
                joblib.dump(pipeline, os.path.join(models_dir, model_filename))
                dataset.model_file.name = os.path.join('models', model_filename)
                dataset.save()

            # Historique
            metadata = {
                'algorithm': algorithm,
                'task': task,
                'feature_columns': feature_cols,
                'metrics': metrics,
                'timestamp': int(time.time()),
                'saved': save_model_choice
            }
            history = json.loads(dataset.training_history_json or "[]")
            history.append(metadata)
            dataset.training_history_json = json.dumps(history)
            dataset.feature_columns_json = json.dumps(feature_cols)
            dataset.save()

            # Contexte template
            context = {
                'dataset': dataset,
                'form': form,
                'dataset_columns': dataset_columns,
                'metrics': metrics,
                'model_ok': model_ok,
                'metadata': metadata,
                'has_model': True,
            }

            return render(request, 'ml/ml_results.html', context)

    else:
        form = TrainModelForm(dataset=dataset, initial={'dataset_id': dataset.id})

    return render(request, 'ml/train_model.html', {
        'dataset': dataset,
        'form': form,
        'dataset_columns': dataset_columns
    })



# ----------------------------
# Vue prédiction / utilisation modèle
# ----------------------------
def use_model(request, model_id=None):

    form = CSVUploadForm()
    context = {
        'form': form,
        'error_message': None,
        'df_html': None,
        'chart': None,
        'dataset': None
    }

    # -------------------------------------------------------------------------
    # 1) Pas d'ID modèle => page vide
    # -------------------------------------------------------------------------
    if model_id is None:
        return render(request, 'ml/use_model.html', context)

    # -------------------------------------------------------------------------
    # 2) Chargement dataset + pipeline ML
    # -------------------------------------------------------------------------
    dataset = get_object_or_404(Dataset, pk=model_id)
    context['dataset'] = dataset

    if not dataset.model_file or not os.path.exists(dataset.model_file.path):
        context['error_message'] = "Aucun modèle associé à ce dataset ou fichier manquant."
        return render(request, 'ml/use_model.html', context)

    try:
        pipeline = joblib.load(dataset.model_file.path)
    except Exception as e:
        context['error_message'] = f"Impossible de charger le modèle : {str(e)}"
        return render(request, 'ml/use_model.html', context)

    # -------------------------------------------------------------------------
    # 3) Lors d'un upload CSV pour prédiction
    # -------------------------------------------------------------------------
    if request.method == 'POST':
        form = CSVUploadForm(request.POST, request.FILES)
        context['form'] = form

        if form.is_valid():
            try:
                csv_file = form.cleaned_data['csv_file']
                df = pd.read_csv(csv_file)

                # Prédiction directe via le pipeline
                df['prediction'] = pipeline.predict(df)

                # Génération du tableau HTML + histogramme
                context['df_html'] = df.to_html(classes="table table-striped table-bordered")
                context['chart'] = generate_plot(df, 'prediction')

            except Exception as e:
                context['error_message'] = f"Erreur lors de la prédiction : {str(e)}"

    return render(request, 'ml/use_model.html', context)

# ----------------------------
# Autres vues : upload, list, clean, plot, delete, save_model
# ----------------------------
def upload_dataset(request):
    if request.method == 'POST':
        form = DatasetForm(request.POST, request.FILES)
        if form.is_valid():
            dataset = form.save()
            return redirect('dataset_list')
    else:
        form = DatasetForm()
    return render(request, 'ml/upload_dataset.html', {'form': form})

def dataset_list(request):
    datasets = Dataset.objects.all()
    return render(request, 'ml/dataset_list.html', {'datasets': datasets})

def view_dataset(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)
    df = pd.read_csv(dataset.file.path)
    table_html = df.head(10).to_html(classes="table table-striped")
    stats_html = df.describe().to_html(classes="table table-bordered")
    numeric_cols = df.select_dtypes(include=['number']).columns
    stats_summary_html = None
    if numeric_cols.any():
        stats_summary = df[numeric_cols].agg(['mean','std','min','max']).transpose()
        stats_summary_html = stats_summary.to_html(classes="table table-bordered")
    return render(request, 'ml/view_dataset.html', {
        'dataset': dataset,
        'table_html': table_html,
        'stats_html': stats_html,
        'stats_summary_html': stats_summary_html
    })

# Les autres vues clean_dataset, plot_dataset, delete_dataset, save_model_view
# restent inchangées.
def clean_dataset(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)
    df = pd.read_csv(dataset.file.path)

    # ----------------------------
    # Nettoyage de base
    # ----------------------------
    df = df.drop_duplicates()

    # Colonnes numériques
    numeric_cols = df.select_dtypes(include=['number']).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    # Colonnes catégorielles
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna('NA')

    # ----------------------------
    # Sauvegarde dataset nettoyé
    # ----------------------------
    cleaned_dir = os.path.join(settings.MEDIA_ROOT, "cleaned_datasets", f"dataset_{dataset.id}")
    os.makedirs(cleaned_dir, exist_ok=True)
    cleaned_filename = f"cleaned_{os.path.basename(dataset.file.name)}"
    cleaned_path = os.path.join(cleaned_dir, cleaned_filename)
    df.to_csv(cleaned_path, index=False)

    # ----------------------------
    # Création des plots
    # ----------------------------
    plots_dir = os.path.join(settings.MEDIA_ROOT, "plots", f"dataset_{dataset.id}")
    os.makedirs(plots_dir, exist_ok=True)
    plot_files = []

    # Colonnes numériques
    for col in numeric_cols:
        plt.figure(figsize=(6,4))
        sns.histplot(df[col], kde=True)
        plot_file = f"{dataset.id}_{col}.png"
        plt.savefig(os.path.join(plots_dir, plot_file))
        plt.close()
        plot_files.append(f"/media/plots/dataset_{dataset.id}/{plot_file}")

    # Colonnes catégorielles
    for col in categorical_cols:
        plt.figure(figsize=(6,4))
        sns.countplot(data=df, x=col)
        plt.xticks(rotation=45)
        plot_file = f"{dataset.id}_{col}_cat.png"
        plt.savefig(os.path.join(plots_dir, plot_file), bbox_inches='tight')
        plt.close()
        plot_files.append(f"/media/plots/dataset_{dataset.id}/{plot_file}")

    # ----------------------------
    # Statistiques descriptives
    # ----------------------------
    stats_html = df.describe(include='all').to_html(classes="table table-bordered")
    stats_summary_html = df[numeric_cols].agg(['mean','std','min','max']).transpose().to_html(classes="table table-bordered") if len(numeric_cols) > 0 else ''

    # ----------------------------
    # Rendu template
    # ----------------------------
    return render(request, 'ml/clean_dataset.html', {
        'dataset': dataset,
        'cleaned_file': f"/media/cleaned_datasets/dataset_{dataset.id}/{cleaned_filename}",
        'table_html': df.head(10).to_html(classes="table table-striped"),
        'stats_html': stats_html,
        'stats_summary_html': stats_summary_html,
        'plot_files': plot_files
    })



def plot_dataset(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)
    df = pd.read_csv(dataset.file.path)
    numeric_cols = df.select_dtypes(include=['number']).columns
    plot_file = None
    if numeric_cols.any():
        col = numeric_cols[0]
        plt.figure(figsize=(6,4))
        sns.histplot(df[col], kde=True)
        plot_file = f"plot_{dataset.id}.png"
        plt.savefig(os.path.join(settings.MEDIA_ROOT, plot_file))
        plt.close()
    return render(request, 'ml/plot_dataset.html', {'dataset': dataset, 'plot_file': f"/media/{plot_file}" if plot_file else None})

def delete_dataset(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)
    dataset.delete()
    messages.success(request, f"Dataset '{dataset.name}' supprimé.")
    return redirect('dataset_list')

def save_model_view(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)

    # Vérifie si un modèle temporaire existe
    temp_path = request.session.get('temp_model_path')
    if not temp_path or not os.path.exists(temp_path):
        messages.error(request, "Aucun modèle à sauvegarder. Entraînez le modèle d'abord.")
        return redirect('train_model')

    model_type = request.session.get('temp_model_type', 'model')

    # Crée le dossier final des modèles
    models_dir = os.path.join(settings.MEDIA_ROOT, 'models')
    os.makedirs(models_dir, exist_ok=True)

    model_filename = f"{dataset.id}_{dataset.name.replace(' ', '_')}_{model_type}.pkl"
    model_path = os.path.join(models_dir, model_filename)

    # Déplace le fichier temporaire vers le dossier final
    os.replace(temp_path, model_path)

    # Met à jour le champ model_file du dataset
    dataset.model_file.name = os.path.join('models', model_filename)
    dataset.save()

    messages.success(request, f"Modèle sauvegardé et lié au dataset sous {model_filename} !")

    # Supprime les infos de session
    for key in ['temp_model_path', 'temp_model_type', 'temp_dataset_id']:
        request.session.pop(key, None)

    return redirect('dataset_list')


def train_model_test_view(request, dataset_id):
    """
    Vue de test pour entraîner un modèle sur un dataset existant.
    Fonctionne pour régression et classification, sans formulaire HTML.
    Affiche directement les résultats dans ml_results.html.
    """
    print("=== train_model_test_view exécutée ===")

    dataset = get_object_or_404(Dataset, id=dataset_id)
    df = pd.read_csv(dataset.file.path)
    dataset_columns = df.columns.tolist()

    # ---- Paramètres test (à adapter) ----
    target_col = 'prix'  # exemple, changer selon ton dataset
    feature_cols = [c for c in df.columns if c != target_col]
    algorithm = 'random_forest'  # peut être 'linear_regression', 'logistic_regression', etc.

    X = df[feature_cols].copy()
    y = df[target_col]

    # ---- Détection type de tâche ----
    task = 'regression' if pd.api.types.is_numeric_dtype(y) else 'classification'
    print(f"Task détectée : {task}")

    # ---- Pipeline ----
    preprocessor = ml_utils.build_preprocessor(df, feature_cols)
    model_instance = ml_utils.get_available_models(task_type=task)[algorithm]
    pipeline = ml_utils.build_pipeline(model_instance, preprocessor)

    # ---- Split train/test ----
    stratify_y = y if (task == 'classification' and y.nunique() > 1 and all(y.value_counts() >= 2)) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    # ---- Entraînement ----
    trained_pipeline = ml_utils.train_model(pipeline, X_train, y_train)

    # ---- Évaluation ----
    metrics = ml_utils.evaluate_model(trained_pipeline, X_test, y_test, task_type=task)

    # ---- S'assurer que toutes les clés existent ----
    if task == 'regression':
        metrics.setdefault('r2', 0.0)
        metrics.setdefault('mse', 0.0)
        metrics.setdefault('mae', 0.0)
        model_ok = metrics['r2'] >= 0.5
    else:
        metrics.setdefault('accuracy', 0.0)
        model_ok = metrics['accuracy'] >= 0.5

    # ---- Feature importances ----
    feature_importances = None
    try:
        fi = trained_pipeline.named_steps['model'].feature_importances_
        feature_importances = dict(zip(feature_cols, fi.tolist()))
    except Exception:
        feature_importances = None

    # ---- Contexte pour template ----
    context = {
        'dataset': dataset,
        'dataset_columns': dataset_columns,
        'has_model': True,
        'model_type': task,
        'metrics': metrics,
        'feature_importances': feature_importances,
        'model_ok': model_ok,
        'form': None,
        'metadata': {
            'algorithm': algorithm,
            'feature_columns': feature_cols
        }
    }

    return render(request, 'ml/ml_results.html', context)


def create_test_csv(request, dataset_id):
    dataset = get_object_or_404(Dataset, id=dataset_id)

    # Charger le dataset principal
    df = pd.read_csv(dataset.file.path)

    # Colonnes à garder (features)
    if dataset.feature_columns_json:
        import json
        feature_cols = json.loads(dataset.feature_columns_json)
    else:
        feature_cols = [c for c in df.columns if c != df.columns[-1]]  # exclusion dernière colonne si target inconnue

    # Création d’un DataFrame test (ex: 5 premières lignes ou sample aléatoire)
    df_test = df[feature_cols].sample(min(5, len(df)))  # 5 lignes max

    # Nom et chemin du fichier test
    test_filename = f"test_{dataset.name}_{dataset.id}.csv"
    test_path = os.path.join(settings.MEDIA_ROOT, 'datasets', 'test', test_filename)
    os.makedirs(os.path.dirname(test_path), exist_ok=True)

    df_test.to_csv(test_path, index=False)

    # Sauvegarde du chemin relatif dans le modèle
    dataset.test_csv_file.name = os.path.join('datasets', 'test', test_filename)
    dataset.save()

    messages.success(request, f"CSV de test créé pour le dataset {dataset.name}.")

    # Redirige vers la vue pour utiliser le modèle
    return redirect('use_model', model_id=dataset.id)

