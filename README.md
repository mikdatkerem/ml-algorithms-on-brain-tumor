# Brain Tumor Classification Project

This notebook demonstrates a machine learning pipeline for classifying brain tumor grades based on various patient and tumor characteristics. The process involves data loading, comprehensive preprocessing, training and evaluating several classification models, and comparing their performance.

## Table of Contents
1.  [Data Loading and Initial Exploration](#data-loading-and-initial-exploration)
2.  [Data Preprocessing](#data-preprocessing)
3.  [Custom Evaluation Functions](#custom-evaluation-functions)
4.  [Model Training and Evaluation](#model-training-and-evaluation)
    *   [K-Nearest Neighbors (KNN)](#k-nearest-neighbors-knn)
    *   [Random Forest](#random-forest)
    *   [Support Vector Machine (SVM)](#support-vector-machine-svm)
    *   [AdaBoost](#adaboost)
    *   [Decision Tree](#decision-tree)
    *   [Logistic Regression](#logistic-regression)
    *   [Naive Bayes](#naive-bayes)
5.  [Results Comparison](#results-comparison)

## Data Loading and Initial Exploration

The project starts by loading the `brain_tumor_dataset.csv` file into a pandas DataFrame. Initial checks are performed to display the first few rows of the dataset and to identify any missing values.

```python
import pandas as pd
import numpy as np

df = pd.read_csv('/content/sample_data/brain_tumor_dataset.csv')
print("Dataset:\n", df.head())
print("Dataset Null Count:\n")
print(df.isnull().sum())
```

## Data Preprocessing

This section handles data cleaning and feature engineering:

Missing Value Imputation: Numerical columns ('Size (cm)', 'Patient Age') are filled with their median, while categorical columns ('Tumor Type', 'Location', 'Grade', 'Gender') are filled with their mode.

Outlier Handling: Outliers in 'Size (cm)' and 'Patient Age' are detected using the Interquartile Range (IQR) method and replaced with the median of their respective columns.

Duplicate Removal: Duplicate rows in the dataset are removed.

Feature Engineering: A new feature, 'Size/Age Ratio', is created by dividing 'Size (cm)' by 'Patient Age'.

Feature Scaling: 'Size (cm)' and 'Patient Age' are scaled using StandardScaler (Z-score normalization).

Categorical Encoding: Categorical features ('Tumor Type', 'Location', 'Gender') are converted into numerical format using one-hot encoding with pd.get_dummies, dropping the first category to avoid multicollinearity.

Data Splitting: The dataset is split into training and testing sets (80% train, 20% test) using train_test_split. The target variable y is 'Grade', and X contains all other features. Features in X_train and X_test are further scaled after one-hot encoding.

```python
# ... (code for data preprocessing)

df = pd.get_dummies(df, columns=['Tumor Type', 'Location', 'Gender'], drop_first=True)

X = df.drop(columns=['Grade'])
y = df['Grade']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train.select_dtypes(include=['float64', 'int64']))
X_test = scaler.transform(X_test.select_dtypes(include=['float64', 'int64']))

print("Eğitim veri boyutu:", X_train.shape, y_train.shape)
print("Test veri boyutu:", X_test.shape, y_test.shape)
```

## Custom Evaluation Functions

Custom functions are defined to calculate and visualize classification metrics:

confusion_matrix_manuel(y_true, y_pred): Computes a confusion matrix.

classification_report_manuel(y_true, y_pred): Generates a classification report including precision, recall, F1-score, and accuracy.

plot_confusion_matrix(y_true, y_pred): Visualizes the confusion matrix using a heatmap.

plot_classification_report(y_true, y_pred): Visualizes precision, recall, and F1-score for each class using a bar plot.

## Model Training and Evaluation

Several machine learning models are trained and evaluated on the preprocessed data.

### K-Nearest Neighbors (KNN)

KNN is tuned using GridSearchCV to find the best hyperparameters. The best model is then used to predict on the test set, and its F1-score and accuracy are reported.

### Random Forest

A Random Forest Classifier is trained with specified hyperparameters. Its performance is evaluated using the custom functions.

### Support Vector Machine (SVM)

An SVM model with a 'poly' kernel is trained and evaluated.

### AdaBoost

An AdaBoost Classifier, using DecisionTreeClassifier as the base estimator, is trained and evaluated.

### Decision Tree

A Decision Tree Classifier is trained and evaluated.

### Logistic Regression

A Logistic Regression model is trained and evaluated.

### Naive Bayes

GaussianNB is tuned using GridSearchCV to find the best var_smoothing parameter. The best model's performance is then evaluated.

## Results Comparison

Finally, the F1-scores and accuracies of all trained models are collected and displayed in pandas DataFrames. Bar plots are generated to visually compare the F1-scores and accuracies of each algorithm, providing a clear overview of their performance on this brain tumor classification task.

```python
# F1-Score Comparison
results_f1 = {
    'Algorithm': ['Random Forest', 'SVM', 'KNN', 'Adaboost','Decision Tree','Logistic Regression','Naive Bayes'],
    'F1-Score': [rf_f1_score, svm_f1_score, knn_f1_score, adaboost_f1_score, dt_f1_score, logistic_f1_score, nb_f1_score]
}
results_df_f1 = pd.DataFrame(results_f1)
print(results_df_f1)

# Accuracy Comparison
results_accuracy = {
    'Algorithm': ['Random Forest', 'SVM', 'KNN', 'Adaboost','Decision Tree','Logistic Regression','Naive Bayes'],
    'Accuracy': [rf_accuracy, svm_accuracy, knn_accuracy, adaboost_accuracy, dt_accuracy, logistic_accuracy, nb_accuracy]
}
results_df_accuracy = pd.DataFrame(results_accuracy)
print(results_df_accuracy)

# ... (plotting code)
```
