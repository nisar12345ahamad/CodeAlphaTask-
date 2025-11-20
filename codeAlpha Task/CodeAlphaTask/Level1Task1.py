#-----------------------------
# ✅ TASK 1: Iris Flower Classification
#-----------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score , classification_report,confusion_matrix

# 1) Load dataset

iris = datasets.load_iris()
 # features: sepal/petal length & width
X = iris.data   
 # labels: 0,1,2              
y = iris.target   

feature_names = iris.feature_names
target_names = iris.target_names

# Optional: pandas DataFrame for inspection
df = pd.DataFrame(X, columns=feature_names)
df['Species'] = [target_names[i] for i in y]
print("Dataset sample (first 5 rows):")
print(df.head())

# 2) Train-test split
X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.20 , random_state=42 , stratify=y)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# 3) Feature scaling

scaler = StandardScaler()
X_train_scaler =scaler.fit_transform(X_train)
X_test_scaler = scaler.fit_transform(X_test)

# 4) Model training
# RandomForestClassifier use kar rahe hain (robust & easy)
Rfc = RandomForestClassifier(n_estimators=100 ,random_state=42 )
Rfc.fit(X_train_scaler , y_train)
print("\nModel trained: RandomForestClassifier (100 trees)")

# 5) Prediction & Evaluation
y_pred = Rfc.predict(X_test_scaler)

acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy on test set: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

print("\nConfusion Matrix (rows=true, cols=pred):")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 6) Feature importances
importances = Rfc.feature_importances_
fi = pd.DataFrame({
    "feature":feature_names,
    "importance":importances
}).sort_values(by="importance",ascending=False)
print("\nFeature importances:")
print(fi.to_string(index=False))

# 7) Visualizations
# Scatter plot: Sepal length vs Sepal width colored by species
plt.figure(figsize=(8,6))
for label in np.unique(y):
    idx =np.where(y==label)
    plt.scatter(X[idx , 0] , X[idx , 1] , label = target_names[label])
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
plt.title("Iris: Sepal length vs Sepal width (all samples)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#  Confusion matrix heatmap (matplotlib only)
plt.figure(figsize=(6,5))
plt.imshow(cm , interpolation='nearest')
plt.title("Confusion Matrix")
plt.xlabel("Predicted label")
plt.xticks([0,1,2], target_names)
plt.yticks([0,1,2], target_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j , i , cm[i,j],ha = "center", va = "center")
plt.colorbar()
plt.tight_layout()
plt.show()

print("\n--- Short steps recap ---")
print("1) Load data, 2) Split train/test, 3) Scale features, 4) Train RandomForest,")
print("5) Predict on test, 6) Evaluate using accuracy/report/cm, 7) Visualize.")