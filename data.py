import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

# 1. Chargement des données
housing = fetch_california_housing(as_frame=True)
df = housing.frame
df["MedHouseVal"] = housing.target

print(df.shape)
print(df.head())
print(df.describe())

# 2. Préparation des données
print(df.isnull().sum())
print(df.duplicated().sum())
df.drop_duplicates(inplace=True)

# Suppression des outliers (IQR)
for col in df.columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 3 * IQR) & (df[col] <= Q3 + 3 * IQR)]

# Séparation features / cible
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Normalisation
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Matrice de corrélation
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Matrice de Corrélation")
plt.tight_layout()
plt.show()

# 3. Apprentissage supervisé - Régression
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE :", mse)
print("RMSE :", np.sqrt(mse))
print("R² :", r2)

# Valeurs réelles vs prédites
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Valeurs réelles")
plt.ylabel("Valeurs prédites")
plt.title("Réel vs Prédit")
plt.tight_layout()
plt.show()

# Importance des features
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh")
plt.title("Importance des variables")
plt.tight_layout()
plt.show()

# Résidus
residus = y_test.values - y_pred
sns.histplot(residus, bins=50, kde=True)
plt.title("Distribution des Résidus")
plt.tight_layout()
plt.show()

# 4. Apprentissage non supervisé - K-Means
# Méthode du coude
inertias = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.plot(range(2, 11), inertias, "bo-")
plt.xlabel("Nombre de clusters")
plt.ylabel("Inertie")
plt.title("Méthode du Coude")
plt.tight_layout()
plt.show()

# Application K-Means avec k=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init="auto")
df["Cluster"] = kmeans.fit_predict(X_scaled)

print(df["Cluster"].value_counts())
print(df.groupby("Cluster").mean().round(2))

# Visualisation géographique
plt.figure(figsize=(9, 6))
plt.scatter(df["Longitude"], df["Latitude"], c=df["Cluster"], cmap="tab10", alpha=0.5, s=5)
plt.colorbar(label="Cluster")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Clusters géographiques")
plt.tight_layout()
plt.show()

# Boxplot prix par cluster
sns.boxplot(x="Cluster", y="MedHouseVal", data=df)
plt.title("Prix médian par cluster")
plt.tight_layout()
plt.show()