import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


data = pd.read_csv("student_data.csv")

feature_col = input("Enter feature column name: ")
target_col = input("Enter target column name: ")


X = data[[feature_col]]
y = data[target_col]


model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
residuals = y - y_pred


plt.figure(figsize=(6,4))
plt.scatter(X.iloc[:, 0], residuals)
plt.axhline(0, color="red")
plt.xlabel(feature_col)
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

