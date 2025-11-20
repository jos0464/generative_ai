from django import forms
from .models import Dataset
import pandas as pd

# ----------------------------
# Formulaire pour uploader un dataset CSV
# ----------------------------
class DatasetForm(forms.ModelForm):
    class Meta:
        model = Dataset
        fields = ['name', 'file']
        widgets = {
            'name': forms.TextInput(attrs={'class': 'form-control'}),
            'file': forms.FileInput(attrs={'class': 'form-control'})
        }


CLASSIFICATION_ALGOS = [
    ('random_forest', 'Random Forest'),
    ('logistic_regression', 'Logistic Regression'),
    ('svm', 'SVM'),
    ('knn', 'KNN'),
    ('gradient_boosting', 'Gradient Boosting'),
]

REGRESSION_ALGOS = [
    ('random_forest', 'Random Forest'),
    ('linear_regression', 'Linear Regression'),
    ('ridge', 'Ridge'),
    ('svr', 'SVR'),
    ('gradient_boosting', 'Gradient Boosting'),
]

HYPERSEARCH_CHOICES = [
    ('none', 'Aucun (default)'),
    ('random', 'RandomizedSearchCV (rapide)'),
    ('grid', 'GridSearchCV (lent mais exhaustif)'),
]

CV_CHOICES = [(str(i), f"{i}-fold") for i in (3, 5, 10)]

class TrainModelForm(forms.Form):
    dataset_id = forms.IntegerField(widget=forms.HiddenInput)
    target_column = forms.ChoiceField(label="Colonne cible", choices=[])
    feature_columns = forms.MultipleChoiceField(
        label="Colonnes/features",
        choices=[],
        widget=forms.CheckboxSelectMultiple,
        required=False
    )
    algorithm = forms.ChoiceField(choices=[], required=True)
    hyper_search = forms.ChoiceField(
        choices=HYPERSEARCH_CHOICES,
        initial='none',
        required=False
    )
    cv = forms.ChoiceField(choices=CV_CHOICES, initial='5', required=False)
    imputation_strategy = forms.ChoiceField(
        choices=[('none','None'),('mean','Mean'),('median','Median'),('most_frequent','Most Frequent')],
        initial='none',
        required=False
    )
    scaling = forms.ChoiceField(
        choices=[('none','None'),('standard','StandardScaler'),('minmax','MinMaxScaler')],
        initial='none',
        required=False
    )
    feature_selection = forms.ChoiceField(
        choices=[('none','None'),('variance','VarianceThreshold'),('kbest','SelectKBest')],
        initial='none',
        required=False
    )
    kbest_k = forms.IntegerField(initial=10, required=False)
    save_model = forms.BooleanField(
        label="Sauvegarder le modèle",
        required=False,
        initial=True,
        help_text="Cochez si vous voulez sauvegarder le modèle entraîné"
    )

    def __init__(self, *args, dataset=None, **kwargs):
        super().__init__(*args, **kwargs)
        if dataset:
            import pandas as pd
            df = pd.read_csv(dataset.file.path)
            self.fields['target_column'].choices = [(c, c) for c in df.columns]
            self.fields['feature_columns'].choices = [(c, c) for c in df.columns]
            # Choix des algos disponibles
            self.fields['algorithm'].choices = [
                ('random_forest','Random Forest'),
                ('linear_regression','Linear Regression'),
                ('ridge','Ridge'),
                ('svm','SVM'),
                ('gradient_boosting','Gradient Boosting'),
                ('logistic_regression','Logistic Regression'),
                ('knn','KNN')
            ]


# ----------------------------
# Formulaire pour uploader un CSV pour prédiction
# ----------------------------
class CSVUploadForm(forms.Form):
    csv_file = forms.FileField(label="Uploader un fichier CSV", widget=forms.ClearableFileInput(attrs={'class': 'form-control'}))

