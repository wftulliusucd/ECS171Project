import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import check_is_fitted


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
    "VisitorType" 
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

    # Split into train/validation/test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    relative_val_size = VALIDATION_SIZE / (1 - TEST_SIZE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=relative_val_size, stratify=y_trainval, random_state=RANDOM_STATE)

    return X_train, X_val, X_test, y_train, y_val, y_test

def create_preprocessor(X_train, rotation_matrix, scale_numerical=True, include_page_values=True,):

    # Treat integer-coded categorical features as nominal
    categorical_columns = [
        col for col in CATEGORICAL_COLUMNS
        if col in X_train.columns]

    binary_columns = [
        col for col in BINARY_COLUMNS
        if col in X_train.columns]

    numerical_columns = get_numerical_columns(X_train,include_page_values)

    #n_features = len(numerical_columns)

    #print("Numerical features:", numerical_columns)
    #print("Number of numerical features:", n_features)

    numeric_steps =  []

    # Numerical preprocessing
    if scale_numerical:
        numeric_steps.append(("quantile", QuantileTransformer(n_quantiles=1000, output_distribution="normal", 
                                                          random_state=RANDOM_STATE)))
    if rotation_matrix is not None:
        numeric_steps.append( ("rotation", OrthogonalRotation(rotation_matrix)))


    numerical_pipeline = (Pipeline(numeric_steps) if numeric_steps else "passthrough")

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("one_hot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQUENCY))])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
            ("bin", "passthrough", binary_columns)])

    return preprocessor


def create_model_pipeline(model, X_train, rotation_matrix, scale_numerical=True, include_page_values=True):

    preprocessor = create_preprocessor(X_train, rotation_matrix, scale_numerical=scale_numerical,
                                       include_page_values=include_page_values)

    pipeline = Pipeline([
        ("feature_engineering",  page_values_transformer),
        ("preprocessor", preprocessor),
        ("model", model)])

    return pipeline

def get_numerical_columns(X_train, include_page_values=True):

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

    if include_page_values and "PageValuesPositive" not in numerical_columns:
        numerical_columns.append("PageValuesPositive")

    return numerical_columns



class OrthogonalRotation(BaseEstimator, TransformerMixin):
    def __init__(self, rotation_matrix):
        self.rotation_matrix = rotation_matrix

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.rotation_matrix_ = np.asarray(self.rotation_matrix)

        #print("Input feature dimensions:", X.shape)
        #print("Rotation matrix dimensions:", self.rotation_matrix_.shape)
        
        if X.shape[1] != self.rotation_matrix_.shape[0]:
            raise ValueError("Rotation matrix dimensions do not match input features.")
        if self.rotation_matrix_.shape[0] != self.rotation_matrix_.shape[1]:
            raise ValueError("Rotation matrix must be square.")
        # Record fitted feature dimensions
        self.n_features_in_ = X.shape[1]

        return self
    
    def transform(self, X):
        check_is_fitted(self, ["rotation_matrix_", "n_features_in_"])

        X = np.asarray(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of input features.")

        return X @ self.rotation_matrix_

def generate_rotation_matrix(n_features, seed):
    rng = np.random.default_rng(seed)

    A = rng.normal(size=(n_features, n_features))
    Q, R = np.linalg.qr(A)

    # Ensure a consistent orientation
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1
    Q = Q @ np.diag(signs)

    return Q

