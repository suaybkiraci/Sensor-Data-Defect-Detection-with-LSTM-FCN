"""
Sensor Data Defect Detection with LSTM-FCN

Problem Definition:
    - Our goal is to predicting whether a product is defective or normal based on sensor data

Dataset:
    - UCI SECOM Manufacturing Data Set
    - https://archive.ics.uci.edu/dataset/179/secom
    - 1567 samples with 590 sensor features
    - Binary classification task (defective is 1, normal is -1)
    - Highly imbalanced dataset with around 10% defective samples

Tools/Technologies:
    - LSTM-FCN: pytorch
    - imbalanced-learn (smote): for balancing the dataset (oversampling)
    
Plan:
    - load_data.py
    - preprocessing.py: filling missing value, normalization and balancing with smote
    - model.py: LSTM + 1D CNN (FCN)
    - train.py
    - test.py

Libraries:
pip install torch torchvision torchaudio pandas numpy scikit-learn matplotlib seaborn tqdm imbalanced-learn

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the SECOM dataset
df = pd.read_csv('secom_data/secom.data', sep= r"\s+", header=None)
labels = pd.read_csv('secom_data/secom_labels.data', sep= r"\s+", header=None)

# add labels to sensor data
df['label'] = labels[0].values

# missing value analysis
missing_values = df.isnull().sum()
total_missing = missing_values.sum()

missing_ratio = (missing_values/len(df)) * 100
missing_ratio = missing_ratio[missing_ratio > 0].sort_values(ascending=False)

# visualize missing values
plt.figure(figsize=(10,6))
sns.barplot(x=missing_ratio.index, y=missing_ratio.values)
plt.title('Missing Value Ratio per Feature')
plt.xlabel('Feature Index')
plt.ylabel('Missing Value Ratio (%)')
plt.xticks([])
plt.show()

# scatter plot on first 2 features
plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x=0, y=1, hue='label', palette='Set1', alpha=0.6)
plt.xlabel('Feature 0')
plt.ylabel('Feature 1')
plt.title('Scatter Plot of First Two Features')
plt.show()