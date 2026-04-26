# Educational Data ETL Pipeline & Regression Modeling

## Operational Summary
A robust Python-based ETL (Extract, Transform, Load) pipeline engineered to ingest, normalize, and model raw educational datasets. The system features modular data cleaning protocols, automated null-value imputation, and one-hot encoding for categorical variables. Additionally, it includes a custom implementation of a Linear Regression model (calculated from scratch without high-level ML libraries) to predict outcomes based on the normalized data, complete with native unit testing for validation.

## Tech Stack
* **Language:** Python
* **Core Libraries:** Pandas
* **Core Concepts:** Data Ingestion, Null Imputation, Categorical Encoding, Feature Engineering, Linear Regression, Mean Squared Error (MSE/RMSE) Calculation, Unit Testing.

## System Architecture

The pipeline is decoupled into discrete functional blocks to ensure maintainability and testability:

### 1. Data Ingestion & Transformation (The ETL Layer)
* **`import_data(file_name)`:** Ingests raw CSV data, filtering for mission-critical columns and enforcing a strict drop-policy for rows missing primary target variables.
* **`impute_numeric_cols(df)`:** Implements a fallback protocol for missing numerical data, automatically calculating and injecting column medians to prevent pipeline failure during the modeling phase.
* **`compute_count_col(df, col)`:** Parses unstructured, comma-separated string data (e.g., class lists) into quantifiable numerical counts for model ingestion.
* **`encode_categorical_col(col)`:** Engineers categorical features using one-hot encoding (Dummy Variables), dropping the K-1 column to prevent multicollinearity in the regression model.

### 2. Analytical Modeling (The Algorithm Layer)
* **`compute_lin_reg(xes, yes)`:** Calculates the slope ($\theta_1$) and y-intercept ($\theta_0$) for a Linear Regression model entirely from mathematical first principles (utilizing correlation and standard deviation) rather than relying on external machine learning libraries.
* **`split_test_train(...)`:** Securely partitions the dataset into training and testing arrays using a randomized seed to ensure reproducible validation.
* **`predict(...)` & Loss Functions:** Applies the derived regression formula to generate predictions, evaluating accuracy through custom `mse_loss` and `rmse_loss` functions.

### 3. Native Validation (The Testing Layer)
* Includes built-in unit tests (`test_mse_loss`, `test_predict`, `test_compute_count_col`) utilizing dummy data to verify the mathematical accuracy and structural integrity of the core functions prior to deployment on live datasets.