import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#  Read CSV
try:
    data = pd.read_csv("student_data.csv")
except FileNotFoundError:
    print("Error: student_data.csv not found.")
    exit(1)

print("Original Columns:")
print(list(data.columns))
print("\nData Preview:")
print(data.head())

#  Clean column names
data.columns = (
    data.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("\nCleaned Columns:")
print(list(data.columns))

#  Select numeric columns automatically
numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
print("\nNumeric columns detected:", numeric_cols)

# Safety check
if len(numeric_cols) < 2:
    raise ValueError("Dataset must have at least TWO numeric columns")

#  Feature & Target
X = data[[numeric_cols[0]]]   # DataFrame (needed for sklearn)
y = data[numeric_cols[1]]     # Series

print(f"\nUsing '{numeric_cols[0]}' as Feature (X)")
print(f"Using '{numeric_cols[1]}' as Target (y)")

#  Train model
model = LinearRegression()
model.fit(X, y)

#  Prediction
y_pred = model.predict(X)

#  Evaluation metrics
print("\nModel Performance:")
print("MAE :", mean_absolute_error(y, y_pred))
print("MSE :", mean_squared_error(y, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y, y_pred)))
print("R2  :", r2_score(y, y_pred))

#  Regression equation
print("\nRegression Equation:")
print(f"y = {model.coef_[0]:.2f}x + {model.intercept_:.2f}")

# Histogram
plt.figure(figsize=(6, 4))
plt.hist(X.iloc[:, 0], bins=10)
plt.xlabel(X.columns[0])
plt.ylabel("Frequency")
plt.title("Histogram of X")
plt.savefig("histogram.png")
print("Histogram saved to histogram.png")

# Box plot
plt.figure(figsize=(6, 4))
plt.boxplot(X.iloc[:, 0])
plt.xlabel(X.columns[0])
plt.title("Box Plot of X")
plt.savefig("boxplot.png")
print("Boxplot saved to boxplot.png")

# Pie chart (CORRECT WAY – aggregated data)
value_counts = X.iloc[:, 0].value_counts()

plt.figure(figsize=(6, 4))
plt.pie(
    value_counts,
    labels=value_counts.index,
    autopct='%1.1f%%'
)
plt.title("Pie Chart of X (Distribution)")
plt.savefig("piechart.png")
print("Pie chart saved to piechart.png")

#bar chart
plt.figure(figsize=(6, 4))
plt.bar(X.iloc[:, 0], y)
plt.xlabel(X.columns[0])
plt.ylabel(y.name)
plt.title("Bar Chart of X vs y")
plt.savefig("barchart.png")
print("Bar chart saved to barchart.png")

#heatmap
plt.figure(figsize=(6, 4))
plt.imshow(X.corr(), cmap='coolwarm', interpolation='nearest')
plt.colorbar()
plt.title("Heatmap of X")
plt.savefig("heatmap.png")
print("Heatmap saved to heatmap.png")

# Scatter + Regression line
# Sort X for proper line
sorted_idx = np.argsort(X.iloc[:, 0])

plt.figure(figsize=(6, 4))

# Scatter: all students
plt.scatter(
    X.iloc[:, 0],
    y,
    label="Actual Data"
)

# Regression line (sorted)
plt.plot(
    X.iloc[sorted_idx, 0],
    y_pred[sorted_idx],
    color="red",
    label="Regression Line"
)

plt.xlabel(X.columns[0])
plt.ylabel(y.name)
plt.title("Linear Regression from CSV")
plt.legend()
plt.savefig("regression.png")
print("Regression plot saved to regression.png")
