import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

data = pd.read_csv("student_data.csv")

target_col = input("Enter target column name: ")

numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

numeric_cols.remove(target_col)

X = data[numeric_cols]
y = data[target_col]

model = LinearRegression()
model.fit(X, y)


print("Features:", numeric_cols)
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
