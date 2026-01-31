# Student Performance Analysis using Machine Learning

## Overview

This project predicts academic scores using Linear and Multiple Regression. It involves data cleaning, Exploratory Data Analysis (EDA), correlation matrices, residual plots, and feature scaling. The goal is to analyze factors affecting student performance and build predictive models.

## Features

- **Data Cleaning**: Handling missing values, renaming columns, and formatting data.
- **Exploratory Data Analysis (EDA)**:
  - Histograms, Box plots, Pie charts, and Bar charts.
  - Correlation Matrix Heatmaps.
- **Machine Learning Models**:
  - **Linear Regression**: Predicting scores based on a single feature.
  - **Multiple Linear Regression (MLR)**: Predicting scores based on multiple features.
- **Model Evaluation**:
  - Metrics: MAE, MSE, RMSE, R2 Score.
  - Residual Plots for error analysis.
- **Feature Scaling**: Standardization of features for better model performance.

## Technologies Used

- **Python**: Core programming language.
- **Pandas**: Data manipulation and analysis.
- **NumPy**: Numerical computing.
- **Matplotlib**: Data visualization.
- **Scikit-Learn**: Machine learning algorithms and metrics.

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/yousufabdullahnirob/ml-new-project-.git
   cd ml-new-project-
   ```

2. **Create and activate a virtual environment (optional but recommended):**

   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Run the Analysis Script

To generate plots and run the main linear regression model:

```bash
python analysis.py
```

This will save visualization images (`regression.png`, `heatmap.png`, etc.) in the project directory.

### Interactive Tools

You can run specific analysis scripts for interactive input:

- **Correlation Matrix**:

  ```bash
  python "Correlation Matrix.py"
  ```

- **Feature Scaling**:

  ```bash
  python "Feature Scaling.py"
  ```

- **Multiple Linear Regression**:

  ```bash
  python "MLR .py"
  ```

- **Residual Plot**:
  ```bash
  python "Residual Plot.py"
  ```

## Dataset

The project uses `student_data.csv` which contains student demographic and performance data.

## Project Structure

- `analysis.py`: Main script for data processing, regression analysis, and saving plots.
- `project.ipynb`: Jupyter Notebook for interactive exploration.
- `Correlation Matrix.py`: Script to generate correlation matrices.
- `Feature Scaling.py`: Script to demonstrate feature scaling.
- `MLR .py`: Script for Multiple Linear Regression.
- `Residual Plot.py`: Script to generate residual plots.
