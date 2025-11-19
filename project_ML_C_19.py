import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib
import warnings

warnings.filterwarnings("ignore")

# ---------------------- #
# 1️⃣ Load data
# ---------------------- #
data = pd.read_csv("covid19_two_classes_sensor_data.csv")

print("✅ Data loaded successfully with shape:", data.shape)
print("Columns:", list(data.columns))
print("Missing values before cleaning:\n", data.isnull().sum())

# ---------------------- #
# 2️⃣ Handle missing values and outliers
# ---------------------- #
for col in data.select_dtypes(include=np.number).columns:
    median_val = data[col].median()
    Q1 = np.percentile(data[col], 25)
    Q3 = np.percentile(data[col], 75)
    IQR = Q3 - Q1
    upper = Q3 + (1.5 * IQR)
    lower = Q1 - (1.5 * IQR)

    # Replace outliers with median
    data.loc[(data[col] > upper) | (data[col] < lower), col] = median_val

# Fill missing numeric values with median
for col in data.select_dtypes(include=np.number).columns:
    data[col] = data[col].fillna(data[col].median())

print("✅ Outliers handled and missing values filled.\n")

# ---------------------- #
# 3️⃣ Split dataset
# ---------------------- #
train_data = data.sample(frac=0.7, random_state=42)
remaining_data = data.drop(train_data.index)
validation_data = remaining_data.sample(frac=0.5, random_state=42)
test_data = remaining_data.drop(validation_data.index)

print("Training Data Class Distribution:")
print(train_data['COVID-19 Status'].value_counts(), "\n")

X_train = train_data.drop(columns=['COVID-19 Status'])
y_train = train_data['COVID-19 Status']

X_val = validation_data.drop(columns=['COVID-19 Status'])
y_val = validation_data['COVID-19 Status']

X_test = test_data.drop(columns=['COVID-19 Status'])
y_test = test_data['COVID-19 Status']

# ---------------------- #
# 4️⃣ Apply SMOTE balancing
# ---------------------- #
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("✅ SMOTE applied. Balanced class distribution:")
print(pd.Series(y_train_bal).value_counts(), "\n")

# ---------------------- #
# 5️⃣ Train models
# ---------------------- #
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"🔹 {name} Accuracy: {acc:.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    print("-" * 60)

# ---------------------- #
# 6️⃣ Select best model
# ---------------------- #
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"🏆 Best model: {best_model_name} with accuracy = {results[best_model_name]:.4f}")

# ---------------------- #
# 7️⃣ Save model and scaler
# ---------------------- #
scaler = StandardScaler()
scaler.fit(X_train_bal)
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("💾 Saved best model as 'best_model.pkl' and scaler as 'scaler.pkl'")

# ---------------------- #
# 8️⃣ Visualizations
# ---------------------- #
if best_model_name == "Decision Tree":
    plt.figure(figsize=(20, 10))
    plot_tree(best_model, feature_names=X_train.columns, filled=True, rounded=True)
    plt.title("Decision Tree Visualization")
    plt.show()

elif best_model_name in ["Random Forest", "Gradient Boosting"]:
    plt.figure(figsize=(10, 6))
    plt.barh(X_train.columns, best_model.feature_importances_)
    plt.title(f"{best_model_name} Feature Importances")
    plt.show()

# ---------------------- #
# 9️⃣ Clustering (PCA + KMeans)
# ---------------------- #
print("\n🔹 Performing clustering visualization...")
data_cluster = data.drop(columns=['COVID-19 Status'])
data_scaled = scaler.fit_transform(data_cluster)

pca = PCA(n_components=2)
reduced_data = pca.fit_transform(data_scaled)

kmeans = KMeans(n_clusters=2, random_state=42)
cluster_labels = kmeans.fit_predict(data_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=cluster_labels, cmap='viridis', s=50)
plt.title("PCA + KMeans Clustering Visualization")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.colorbar(label="Cluster Label")
plt.show()

print("✅ Clustering complete.")
