import pandas as pd
import numpy as np

# Read CSV (FIXED FILE)
data = pd.read_csv("student_data.csv")

# Select only numeric columns
numeric_cols = data.select_dtypes(include=[np.number])

# Correlation Matrix
print("Correlation Matrix:")
print(numeric_cols.corr())


