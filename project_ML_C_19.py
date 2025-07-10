import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn import svm
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score



# Load data
data = pd.read_csv("C:\\Users\\Ahmad\\Desktop\\data_set\\covid19_two_classes_sensor_data.csv")

# Handle missing values and outliers
# data.dropna(inplace=True)

for cols in data.select_dtypes(include=np.number).columns:
    # plt.boxplot(data[cols])
    # plt.show()
    median_data_cols = data[cols].median()
    Q1 = np.percentile(data[cols], 25)
    Q3 = np.percentile(data[cols], 75)
    IQR = Q3 - Q1
    Upper = Q3 + (1.5 * IQR)
    Lower = Q1 - (1.5 * IQR)
    col_outliers = []
    for i in data[cols].index:
        value = data.at[i, cols]
        if value > Upper or value < Lower:
            col_outliers.append(value)
            data.at[i, cols] = median_data_cols
    print("Outliers in column:", cols, "Count:", len(col_outliers))




print(data.isnull().sum())

# for cols in data.select_dtypes(include=np.number).columns:
#     data[cols].fillna(data[cols].mean(), inplace=True)
         


for cols in data.select_dtypes(include=np.number).columns:
    # plt.boxplot(data[cols])
    # plt.show()
    Q1 = np.percentile(data[cols], 25)
    Q3 = np.percentile(data[cols], 75)
    IQR = Q3 - Q1
    Upper = Q3 + (1.5 * IQR)
    Lower = Q1 - (1.5 * IQR)
    col_outliers = []
    for i in data[cols].index:
        value = data.at[i, cols]
        if value > Upper or value < Lower:
            col_outliers.append(value)
    print("Outliers in column:", cols, "Count:", len(col_outliers))








# Split data into training (70%), validation (15%), and testing (15%) sets
train_data = data.sample(frac=0.7, random_state=42)
r_data = data.drop(train_data.index)

validation_data = r_data.sample(frac=0.5, random_state=42)
test_data = r_data.drop(validation_data.index)

# Check class distributions
print("Training Data Class Distribution:")
print(train_data['COVID-19 Status'].value_counts())



# print("Validation Data Class Distribution:")
# print(validation_data['COVID-19 Status'].value_counts())

# print("Testing Data Class Distribution:")
# print(test_data['COVID-19 Status'].value_counts())



# Prepare features and labels for each dataset
X_train = train_data.drop(columns=['COVID-19 Status'])
y_train = train_data['COVID-19 Status']

X_validation = validation_data.drop(columns=['COVID-19 Status'])
y_validation = validation_data['COVID-19 Status']

X_test = test_data.drop(columns=['COVID-19 Status'])
y_test = test_data['COVID-19 Status']

# Balance training data using SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Create balanced training DataFrame
balanced_train_data = pd.DataFrame(X_train_resampled, columns=X_train.columns)
balanced_train_data['COVID-19 Status'] = y_train_resampled

# Final datasets for training
X_train_final = balanced_train_data.drop(columns=['COVID-19 Status'])
y_train_final = balanced_train_data['COVID-19 Status']




# Train the Decision Tree model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_final, y_train_final)



# Evaluate the model
print("Training Accuracy:", model.score(X_train_final, y_train_final))
print("Validation Accuracy:", model.score(X_validation, y_validation))
print("Testing Accuracy:", model.score(X_test, y_test))



# Generate evaluation metrics

predictions_D_T = model.predict(X_test)
print("Acuraccy to Decision Tree :: ",accuracy_score(y_test, predictions_D_T))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions_D_T))

#///// print("Classification Report:")
#/////print(classification_report(y_test, predictions))
# cm = confusion_matrix(y_test, predictions)
# acc = float(cm.diagonal().sum() / len(y_test))
# print("Model Accuracy:", acc * 100, "%")

# Visualize the decision tree
plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=X_train_final.columns, class_names=model.classes_, filled=True, rounded=True)
plt.show()





# Train and evaluate Random Forest
print("############### Using RandomForest ######################")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_final, y_train_final)

print("Training Accuracy:", rf_model.score(X_train_final, y_train_final))
print("Validation Accuracy:", rf_model.score(X_validation, y_validation))
print("Testing Accuracy:", rf_model.score(X_test, y_test))


predictions_R_F=rf_model.predict(X_test)

print("Accuracy use RandomForest ::",accuracy_score(y_test,predictions_R_F))

# Visualize feature importances
plt.figure(figsize=(10, 6))
plt.barh(X_train_final.columns, rf_model.feature_importances_)
plt.title('Feature Importances')
plt.show()





# Train and evaluate Gradient Boosting
print("############### Using GradientBoosting ######################")
gb_model = GradientBoostingClassifier(random_state=42)
gb_model.fit(X_train_final, y_train_final)

print("Training Accuracy:", gb_model.score(X_train_final, y_train_final))
print("Validation Accuracy:", gb_model.score(X_validation, y_validation))
print("Testing Accuracy:", gb_model.score(X_test, y_test))

predictions_G_B=gb_model.predict(X_test)

print("Accuracy use GradientBoosting ::",accuracy_score(y_test,predictions_G_B))


# Visualize feature importances
plt.figure(figsize=(10, 6))
plt.barh(X_train_final.columns, gb_model.feature_importances_)
plt.title('Feature Importances')
plt.show()










# Interactive user input for predictions
print("Enter patient symptoms for prediction:")
Examiner_data = []
for symptom in range(len(X_train.columns)):
    col_name = X_train.columns[symptom]
    if X_train[col_name].dtype == float:
        input_value = float(input(f"Please enter your {col_name}: "))
    else:
        input_value = int(input(f"Please enter your {col_name}: "))
    Examiner_data.append(input_value)

Examiner_data = np.array(Examiner_data).reshape(1, -1)
Examiner_data = pd.DataFrame(Examiner_data, columns=X_train.columns)
Examiner_result = model.predict(Examiner_data)
print("Predicted COVID-19 Status:", Examiner_result)








#####Clustering ########
data_cluster = data.drop(columns=['COVID-19 Status'])
# Scale the data
scaler = StandardScaler()
data_cluster_scaled = scaler.fit_transform(data_cluster)
# Perform K-Means clustering
n_clusters = 2
kmeans = KMeans(n_clusters=n_clusters, random_state=27)
cluster_labels = kmeans.fit_predict(data_cluster_scaled)
# Add cluster labels to the original data
data['Cluster'] = cluster_labels
# Visualize clusters with PCA
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(data_cluster_scaled)
####Visualize
plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=cluster_labels, cmap='viridis', s=50)
plt.title("Cluster Visualization")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.colorbar(label="Cluster Label")
plt.show()







