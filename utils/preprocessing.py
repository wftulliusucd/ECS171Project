import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer


DATA_PATH = "dataset/online_shoppers_intention.csv"
TARGET_COLUMN = "Revenue"
POSITIVE_LABEL = True

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
RANDOM_STATE = 20
MIN_CATEGORY_FREQUENCY = 50 #Threshold for grouping infrequent categories after one-hot encoding

CATEGORICAL_COLUMNS = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Month",
    "VisitorType" # TODO has three categories including mysterious "Other" (should be binary?)
]

BINARY_COLUMNS = [
    "Weekend"
]

# Disables/enables "Page Values" feature for experimentation while also creating a 
# Page Value > 0 indicator for all models
def add_page_values_feature(X, include_page_values=True):
    X = X.copy()

    if "PageValues" not in X.columns:
        return X

    if include_page_values:
        X["PageValuesPositive"] = (X["PageValues"] > 0).astype(int)
    else:
        X = X.drop(columns=["PageValues"])

    return X

# transform dataset on select models
page_values_transformer = FunctionTransformer(add_page_values_feature, 
                                              kw_args={"include_page_values": True},
                                              validate=False)

def load_and_split_dataset():
    data = pd.read_csv(DATA_PATH)
    if data.isnull().values.any():
        raise ValueError("Dataset unexpectedly contains missing values.")

    # drop exact duplicates before splitting
    original_count = len(data)
    data = data.drop_duplicates(keep="first").reset_index(drop=True)

    #print(f"Original rows: {original_count}")
    #print(f"Duplicates removed: {original_count - len(data)}")
    #print(f"Remaining rows: {len(data)}")

    # Error checking
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    if data[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Target must contain exactly two classes.")

    if POSITIVE_LABEL not in data[TARGET_COLUMN].values:
        raise ValueError("Positive label not found in target.")

    # Separate features and target
    X = data.drop(columns=[TARGET_COLUMN]).copy()
    y = (data[TARGET_COLUMN] == POSITIVE_LABEL).astype(int)

    #print(f"Positive class rate: {y.mean():.3%}")

    # Split into train/validation/test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    relative_val_size = VALIDATION_SIZE / (1 - TEST_SIZE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=relative_val_size, stratify=y_trainval, random_state=RANDOM_STATE)

    return X_train, X_val, X_test, y_train, y_val, y_test

def create_preprocessor(X_train, scale_numerical=True, include_page_values=True):
    # TODO make sure columns look right/page values logic is correct

    # Treat integer-coded categorical features as nominal
    categorical_columns = [
        col for col in CATEGORICAL_COLUMNS
        if col in X_train.columns]

    binary_columns = [
        col for col in BINARY_COLUMNS
        if col in X_train.columns]

    numerical_columns = [
        col for col in X_train.columns
        if col not in categorical_columns + binary_columns]

    if not include_page_values and "PageValues" in numerical_columns:
        numerical_columns.remove("PageValues")

    if include_page_values:
        numerical_columns.append("PageValuesPositive")

    # Numerical preprocessing
    if scale_numerical:
        numerical_pipeline = (QuantileTransformer(n_quantiles=1000, output_distribution="normal", 
                                                  random_state=RANDOM_STATE))
    else:
        numerical_pipeline = "passthrough"

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQUENCY))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
            ("bin", "passthrough", binary_columns)])

    return preprocessor


def create_model_pipeline(model, X_train, scale_numerical=True, include_page_values=True):

    preprocessor = create_preprocessor(X_train, scale_numerical=scale_numerical,
                                       include_page_values=include_page_values)

    pipeline = Pipeline([
        ("feature_engineering",  page_values_transformer),
        ("preprocessor", preprocessor),
        ("model", model)])

    return pipeline
