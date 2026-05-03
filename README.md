# Technical Evaluation Submission - JobAxle

This repository contains an end-to-end mobile phone pricing project built in Jupyter notebooks. The workflow starts with raw data inspection and cleaning, then moves into model training, evaluation, selection, export, inference, and clustering analysis.

## Repository Structure

```text
TechnicalEvalSubmission/
├── DataCleaning.ipynb
├── ModelTrainingAndEvaluations.ipynb
├── mobilephones.csv
├── mobilephones_Cleaned.csv
├── best_price_model.pkl
├── requirements.txt
└── README.md
```

## Project Overview

The project solves a practical pricing problem for mobile phone listings:

- inspect the raw dataset and identify data quality issues
- clean and standardize inconsistent fields
- engineer usable numeric features from text-heavy columns
- train and compare multiple regression models
- select the best model using holdout performance and cross-validation
- export the selected model for reuse
- predict the price of unseen mobile listings
- discover customer/product groups with clustering

## Notebook 1: DataCleaning.ipynb

This notebook focuses on preparing the dataset for modeling.

### Main tasks implemented

- load the raw dataset from `mobilephones.csv`
- inspect dataset shape, columns, types, null counts, and sample rows
- remove irrelevant columns such as seller and location metadata
- clean the `price` field into `Price_Cleaned`
- filter unrealistic prices
- clean and standardize key specification columns:
  - storage
  - RAM
  - screen size
  - back camera megapixels
- extract missing specification values from the description column where possible
- correct suspicious values using domain-aware rules
- extract brand and model information from the title field
- encode categorical variables such as `negotiable` and `Brand_Model`
- impute missing values with KNN-based logic where needed
- remove rows that still lack all key specifications
- export the final cleaned dataset to `mobilephones_Cleaned.csv`

### Output file produced

- `mobilephones_Cleaned.csv`

## Notebook 2: ModelTrainingAndEvaluations.ipynb

This notebook uses the cleaned dataset to train, compare, and interpret models.

### Main tasks implemented

#### 0. Data loading
- load `mobilephones_Cleaned.csv`
- inspect basic price statistics and preview the data

#### 1. Dataset split
- define the feature set and target price column
- create train/test splits with a reproducible random seed
- justify the 80/20 split

#### 2. Linear Regression
- train a baseline linear regression model
- generate predictions for train and test sets
- interpret coefficients and intercept
- evaluate using MAE, RMSE, and R²

#### 3. Decision Tree depth analysis
- train decision trees across multiple max depths
- compare train and test error across depths
- visualize overfitting behavior
- select the best depth using test MAE
- report cross-validation MAE and tree complexity

#### 4. Feature scaling and model comparison
- apply scaling where appropriate
- compare linear regression and decision tree performance
- evaluate test MAE, RMSE, R², and cross-validation MAE

#### 5. KNN implementation and hyperparameter tuning
- build a KNN regression pipeline with standard scaling
- tune neighbors, distance weighting, and Minkowski power
- evaluate the best tuned KNN model
- visualize CV MAE across tuning choices

#### 6. Best model export and reload
- compare candidate models
- select the best model by test MAE
- export the best model to `best_price_model.pkl`
- reload the artifact and verify predictions

#### 7. Prediction on unseen data
- create a sample unseen phone listing
- align feature columns with the trained model
- predict a price for the new sample

#### 8. Clustering for group patterns
- apply K-Means clustering to product-specification features
- use silhouette score to choose the number of clusters
- generate cluster profiles and interpret patterns
- create interactive PCA and silhouette visualizations

#### 9. Best model justification
- explain why the selected model is the most reliable choice
- emphasize holdout test performance and cross-validation stability

#### 10. Real-world problem framing and tradeoffs
- describe the mobile price estimation use case
- compare the strengths and weaknesses of linear regression, decision tree, and KNN
- justify the final model choice in terms of accuracy, generalization, and usability

## Generated Artifacts

- `mobilephones_Cleaned.csv` - cleaned modeling dataset
- `best_price_model.pkl` - exported best-performing model artifact

## Suggested Environment

Install the project dependencies with `requirements.txt` before running the notebooks.

```bash
pip install -r requirements.txt
```

The notebooks use the following Python packages:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- plotly
- joblib

## How To Reproduce

1. Open `DataCleaning.ipynb` and run the cells from top to bottom.
2. Confirm that `mobilephones_Cleaned.csv` is generated in the project root.
3. Open `ModelTrainingAndEvaluations.ipynb` and run the cells from top to bottom.
4. Review the model comparison tables, plots, exported model artifact, and clustering output.

## Notes

- The project is organized as a notebook-driven workflow, so the order of execution matters.
- The feature engineering steps in the cleaning notebook are required before the training notebook can run successfully.
- If you want to change the sample unseen phone in the inference section, update the values in the prediction cell and rerun it.
