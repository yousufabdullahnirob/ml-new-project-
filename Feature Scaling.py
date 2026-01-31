import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


data = pd.read_csv("student_data.csv")


feature_col = input("Enter feature column name: ")


X = data[[feature_col]]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Original values:")
print(X.head())

print("\nScaled values:")
print(X_scaled[:5])
