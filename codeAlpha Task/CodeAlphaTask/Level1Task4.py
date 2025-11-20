#-----------------------------
# ✅ TASK 4 : Predict future sales based on factors like advertising spend, target segment and platform.
#-----------------------------

import warnings
warnings.filterwarnings("ignore")

import statsmodels.api as sm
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
df = pd.read_csv("CodeAlphaTask/Advertising.csv")
print("Loaded rows:", len(df))
print("Columns:", df.columns.tolist())
print(df.shape)
print(df.head())
print(df.describe())
print(df.isna().sum())

# Exploratory Data Analysis (EDA)
sns.pairplot(df[['TV','Radio','Newspaper','Sales']])
plt.show()

corr = df[['TV','Radio','Newspaper','Sales']].corr()
print(corr)
sns.heatmap(corr , annot=True)
plt.show()

# Dekh corr se kaunse channel ka sales se strong relation hai.
# Scatter plots se linearity, outliers check kar.

# Preprocessing / features
X = df[['TV','Radio','Newspaper']]
y = df['Sales']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# OLS (Ordinary Least Squares) linear regression
X_sm = sm.add_constant(X_train)
ols = sm.OLS(y_train ,X_sm).fit()
print(ols.summary())

X_test_sm = sm.add_constant(X_test)
pred = ols.predict(X_test_sm)

mea = mean_absolute_error(y_test , pred)
rmse = mean_squared_error(y_test , pred)
print("MSE:",mea , "RMSE:",rmse)

# Elasticity (log–log) — % change interpretation
df2 = df[(df['Sales']>0) & (df['TV']>0) & (df['Radio']>0) & (df['Newspaper']>0)]
df2['log_sales'] = np.log(df2['Sales'])
df2['log_TV'] = np.log(df2['Radio'])
df2['log_Radio'] = np.log(df2['Radio'])
df2['log_Newspaper'] = np.log(df2['Newspaper'])

Xl = df2[['log_TV','log_Radio','log_Newspaper']]
yl = df2['log_sales']
Xl = sm.add_constant(Xl)
log_model = sm.OLS(yl,Xl).fit()
print(log_model.summary())

# Non-linear / better predictive model (XGBoost / RandomForest)
from xgboost import XGBRegressor
model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)
pred_xgb = model.predict(X_test)
print("XGB MAE:", mean_absolute_error(y_test, pred_xgb))

import matplotlib.pyplot as plt
feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(feat_imp)
feat_imp.plot(kind='bar')
plt.show()

import shap
masker = shap.maskers.Independent(X_train)
explainer = shap.Explainer(model.predict, masker)
shap_values = explainer(X_test)
shap.summary_plot(shap_values, X_test)
plt.show()

# Model selection & validation
rf = RandomForestRegressor(n_estimators=200,random_state=42)
scores = -cross_val_score(rf, X, y, cv=5, scoring='neg_mean_absolute_error')
print("CV MAE:", scores.mean())

# Advertising impact & scenario analysis
beta_TV = ols.params['TV'] # marginal sales per unit ad spend
delta_pct = 0.10
current_TV_spend = df['TV'].sum()
delta_Spend = current_TV_spend * delta_pct
incremental_sales = beta_TV * delta_Spend
margin_per_sales = 10.0 # example rupees per sale — set real value
incremental_revenue = incremental_sales * margin_per_sales
roi = (incremental_revenue - delta_Spend) / delta_Spend
print("Incremental sales:", incremental_sales, "ROI:", roi)

# Use log–log elasticity (percent)
e_TV = 0.10
baseline_sales = df['Sales'].sum()
predicted_sales = baseline_sales * (1 + e_TV * 0.10)

# Use model predict for scenario (preferred)
X_base = X.copy()
X_scenario = X_base.copy()
X_scenario['TV'] = X_scenario['TV'] * 1.10   # increase 10%
pred_base = model.predict(X_base).sum()
pred_scenario = model.predict(X_scenario).sum()
print("Predicted total sales change:", pred_scenario - pred_base)

# Diagnostics & assumptions (OLS)
# VIF
from statsmodels.stats.outliers_influence import variance_inflation_factor
X_vif = sm.add_constant(X)
vif = pd.DataFrame()
vif["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
vif["feature"] = X_vif.columns
print(vif)

