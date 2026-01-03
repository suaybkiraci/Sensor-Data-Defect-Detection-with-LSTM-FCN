import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import torch
from torch.utils.data import TensorDataset, DataLoader

df=pd.read_csv('secom_data/secom.data', sep= r"\s+", header=None)
labels=pd.read_csv('secom_data/secom_labels.data', sep= r"\s+", header=None)
df['label'] = labels[0].values

# remove features with more than 90% missing values for better accuracy
missing_ratio = df.isnull().mean()
df = df.loc[:, missing_ratio <= 0.9]

# fill missing values with column mean
df.fillna(df.mean(), inplace=True)

# transform labels: defective (1) to 1, normal (-1) to 0
df['label'] = df['label'].apply(lambda x: 1 if x == 1 else 0)

# separate features and labels
X = df.drop(columns=['label']).values
y = df['label'].values

# normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# balance the dataset using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)

# convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# create DataLoaders
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

