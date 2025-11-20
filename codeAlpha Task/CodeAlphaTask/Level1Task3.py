#-----------------------------
# ✅ TASK 3 : Car Price Prediction with Machine Learning
#-----------------------------

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,OrdinalEncoder , FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor ,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import joblib

# Load data
df = pd.read_csv("CodeAlphaTask/car data.csv")
print("Loaded rows:", len(df))
print("Columns:", df.columns.tolist())
print(df.head())

# Quick cleaning & feature-engineering
# strip columns names :
df.columns = df.columns.str.strip()

# Drop exact duplicates & rows with missing target
df = df.drop_duplicates().dropna(subset=["Selling_Price"]).reset_index(drop=True)

# Ensure numeric columns are numeric
for c in ["Year", "Present_Price", "Driven_kms", "Owner"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c] ,errors="coerce")

# Create 'age' feature (car age)
current_year = datetime.now().year
if "Year" in df.columns:
    df["age"] = current_year - df["Year"]

# km per year (guard divide by zero)
if "Driven_kms" in df.columns and "age" in df.columns:
    df["km_per_year"] = df.apply(lambda r : r["Driven_kms"] / r["age"] if(r["age"] and r["age"] >0) else r["Driven_kms"], axis=1)

# Extract brand from Car_Name (first token) — helpful for brand goodwill
if "Car_Name" in df.columns:
    df["brand"] = df["Car_Name"].astype(str).str.split().str[0].str.title()

# Optional: transform categorical values consistency
if "Fuel_Type" in df.columns:
    df["Fuel_Type"] = df["Fuel_Type"].str.title()
if "Transmission" in df.columns:
    df["Transmission"] = df["Transmission"].str.title()
if "Selling_type" in df.columns:
    df["Selling_type"] = df["Selling_type"].str.title()

# 3) Target transform (log) if needed
if "Selling_price":
    df["y"] = np.log1p(df["Selling_Price"])
else:
    df["y"] = df["Selling_Price"]

# Select features to use (adjust if you want other cols)
feature_condidates = []
for c in ["Present_Price", "Driven_kms", "age", "km_per_year", "Owner"]:
    if c in df.columns:
        feature_condidates.append(c)
for c in ["brand", "Fuel_Type", "Transmission", "Selling_type"]:
    if c in df.columns:
        feature_condidates.append(c)

print("Using features:", feature_condidates)

X = df[feature_condidates]
y = df["y"]

# 5) Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
print("Train size:", X_train.shape, "Test size:", X_test.shape)

# Preprocessing pipelines
numeric_cols = [c for c in feature_condidates if X[c].dtype.kind in "biufc"]
cat_cls = [c for c in feature_condidates if c not in numeric_cols]

numeric_transformer = Pipeline(steps=[
    ("imputer" , SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transform = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="constant" , fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore",sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num",numeric_transformer,numeric_cols),
    ("cat" , categorical_transform, cat_cls)
],remainder = "drop")

# 7) Model pipeline
model = RandomForestRegressor(n_estimators = 200 , random_state=42 , n_jobs=-1)
pipe = Pipeline(steps=[("preprocessor",preprocessor),
                       ("model",RandomForestRegressor(random_state=42))
                       ])


# 8) Cross-validated performance on train
cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="neg_mean_squared_error", n_jobs=-1)
rmse = np.sqrt(-cv_scores.mean())
print("Cross-Validation RMSE:", rmse)

# Fit on full train
pipe.fit(X_train , y_train)

# Evaluate on test
y_pred = pipe.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)
print("RMSE:", round(test_rmse,4), "MAE:", round(test_mae,4), "R2:", round(test_r2,4))


# Feature importance (for RandomForest)
# Build feature names after transformation

feature_names = numeric_cols.copy()
if cat_cls:
    ohe = pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    categories = ohe.categories_
    for col , cats in zip(cat_cls,categories):
        feature_names +=  [f"{col}__{cat}" for cat in cats]


try:
    importances = pipe.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values("importance", ascending=False).head(20)
    print("\nTop feature importances:")
    print(fi.to_string(index=False))
    # plot
    plt.figure(figsize=(8,6))
    sns.barplot(x="importance", y="feature", data=fi, palette="viridis")
    plt.title("Top feature importances")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("Could not compute feature importances:", e)

# Save pipeline
joblib.dump(pipe, "car_price_pipeline.joblib")
print("\nSaved pipeline to 'car_price_pipeline.joblib'")