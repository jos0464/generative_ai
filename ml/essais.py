import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import time

# ----------------------------
# Fonction preprocessing
# ----------------------------
def build_preprocessor(df, feature_cols):
    numeric_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_features = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]

    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])
    return preprocessor

# ----------------------------
# 1️⃣ Charger le dataset
# ----------------------------
df = pd.read_csv(r"C:\Users\josep\PycharmProjects\GenerativeAI\media\datasets\maisons_100.csv")

target_col = 'prix'
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols].copy()
y = df[target_col]

# Forcer les colonnes catégorielles en string
for col in X.select_dtypes(include='object').columns:
    X[col] = X[col].astype(str)

# ----------------------------
# 2️⃣ Pipeline complet
# ----------------------------
preprocessor = build_preprocessor(df, feature_cols)
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', LinearRegression())
])

# ----------------------------
# 3️⃣ Split train/test
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# 4️⃣ Entraîner
# ----------------------------
pipeline.fit(X_train, y_train)

# ----------------------------
# 5️⃣ Prédire et évaluer
# ----------------------------
y_pred = pipeline.predict(X_test)
print("R² :", r2_score(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("MAE :", mean_absolute_error(y_test, y_pred))

# ----------------------------
# 6️⃣ Sauvegarder
# ----------------------------
if r2_score(y_test, y_pred) >= 0.5:
    path = f"model_{int(time.time())}.joblib"
    joblib.dump(pipeline, path)
    print("Pipeline sauvegardé :", path)
else:
    print("Modèle pas assez performant pour être sauvegardé.")
