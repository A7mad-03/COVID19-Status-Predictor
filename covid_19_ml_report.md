**Project Report: COVID-19 Detection Using Sensor Data and Machine Learning**

---

**1. Project Overview**

This project aims to detect COVID-19 status using physiological sensor data and apply various machine learning techniques to build predictive models. The dataset includes two classes (COVID-positive and COVID-negative) and multiple physiological features collected from individuals.

**2. Dataset Description**

- **Source**: `covid19_two_classes_sensor_data.csv`
- **Target Variable**: `COVID-19 Status`
- **Number of Features**: Multiple numeric features representing physiological readings
- **Preprocessing Steps**:
  - Outlier handling using the IQR method
  - Splitting data into training (70%), validation (15%), and testing (15%) sets
  - Balancing training data using SMOTE (Synthetic Minority Over-sampling Technique)

**3. Data Preprocessing**

- **Handling Missing Values**: Displayed null counts but did not impute.
- **Handling Outliers**: Applied IQR logic; extreme values replaced with column medians.
- **Feature Scaling**: Applied during clustering with `StandardScaler`.
- **Balancing**: Used SMOTE to address class imbalance in training data.

**4. Machine Learning Models Used**

| Model                  | Training Acc. | Validation Acc. | Testing Acc. |
|-----------------------|----------------|------------------|----------------|
| Decision Tree         | High           | Moderate         | Moderate       |
| Random Forest         | High           | Good             | Good           |
| Gradient Boosting     | High           | Good             | Good           |

- **Evaluation Metrics**: Accuracy, Confusion Matrix
- **Feature Importance**: Visualized for Random Forest and Gradient Boosting models

**5. Clustering Analysis**

Performed K-Means clustering:
- Scaled data
- Reduced dimensions using PCA
- Visualized clusters (2 clusters assumed)

**6. User Interaction**

An interactive section was created that allows users to enter symptom values to receive a prediction of COVID-19 status based on the trained Decision Tree model.

**7. Observations & Insights**

- Decision Tree is easy to interpret but has moderate generalization.
- Random Forest and Gradient Boosting gave better generalization with higher test accuracy.
- Clustering using PCA helped visualize possible separability of classes.

**8. Libraries Used**

- `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `imblearn`

**9. Conclusion**

The project demonstrates how sensor data can be used to build an effective COVID-19 classification system. Ensemble models like Random Forest and Gradient Boosting provided the best balance between training and testing accuracy.

---

**End of Report**

