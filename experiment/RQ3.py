
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from utils.preprocessing import (
    load_and_split_dataset,
    create_model_pipeline,
    generate_rotation_matrix,
    RANDOM_STATE
)

from utils.tuning import (
    lr_params,
    rf_params,
    xgb_params,
    mlp_params
)

from models.logistic_regression import create_model as create_lr
from models.random_forest import create_model as create_rf
from models.xgboost import create_model as create_xgb
from models.mlp import create_model as create_mlp

from utils.evaluation import evaluate_model

N_ITER = 30
N_SPLITS = 5

# Number of independent random rotations
ROTATION_SEEDS = range(10)


MODELS = {
    "Logistic Regression": (create_lr, lr_params),
    "Random Forest": (create_rf, rf_params),
    "XGBoost": (create_xgb, xgb_params),
    "MLP": (create_mlp, mlp_params)
}


SCORING = { "roc_auc": "roc_auc","pr_auc": "average_precision","f1": "f1"}


def run_search(
    model_factory,
    params,
    X_train,
    y_train,
    rotation_matrix=None
):
    model = model_factory()

    pipeline = create_model_pipeline(
        model,
        X_train,
        rotation_matrix=rotation_matrix,
        scale_numerical=True,
        include_page_values=True
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=N_ITER,
        scoring=SCORING,
        refit="pr_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        verbose=1,
        n_jobs=-2
    )

    search.fit(X_train, y_train)

    return search


def run_rq3():
    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_and_split_dataset()
    )

    # Identify the numerical columns using the same definition
    # as your preprocessing function.
    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Exclude binary and integer-coded categorical columns
    # if your preprocessing treats them as categorical.
    # Use the same numerical-column selection as create_model_pipeline.

    n_features = len(numerical_columns)

    results = []

    for model_name, (model_factory, params) in MODELS.items():

        print(f"\nRunning unrotated baseline: {model_name}")

        # Unrotated baseline
        baseline_search = run_search(
            model_factory,
            params,
            X_train,
            y_train,
            rotation_matrix=None
        )

        baseline_model = baseline_search.best_estimator_

        baseline_metrics = evaluate_model(
            baseline_model,
            X_test,
            y_test
        )

        baseline_pr_auc = baseline_metrics["PR-AUC"]

        results.append({
            "Model": model_name,
            "Rotation Seed": None,
            "Condition": "Unrotated",
            "CV PR-AUC": baseline_search.best_score_,
            "Test ROC-AUC": baseline_metrics["ROC-AUC"],
            "Test PR-AUC": baseline_pr_auc,
            "Test F1": baseline_metrics["F1"],
            "PR-AUC Change": 0.0,
            "Best Parameters": baseline_search.best_params_
        })

        # Rotated experiments
        for seed in ROTATION_SEEDS:

            print(
                f"\nRunning {model_name} with rotation seed {seed}"
            )

         
            Q = generate_rotation_matrix(n_features, seed)
            print("Rotation matrix shape:", Q.shape)

            rotated_search = run_search(
                model_factory,
                params,
                X_train,
                y_train,
                rotation_matrix=Q
            )

            rotated_model = rotated_search.best_estimator_

            rotated_metrics = evaluate_model(
                rotated_model,
                X_test,
                y_test
            )

            results.append({
                "Model": model_name,
                "Rotation Seed": seed,
                "Condition": "Rotated",
                "CV PR-AUC": rotated_search.best_score_,
                "Test ROC-AUC": rotated_metrics["ROC-AUC"],
                "Test PR-AUC": rotated_metrics["PR-AUC"],
                "Test F1": rotated_metrics["F1"],
                "PR-AUC Change": (
                    rotated_metrics["PR-AUC"] - baseline_pr_auc
                ),
                "Best Parameters": rotated_search.best_params_
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "rq3_rotation_results.csv",
        index=False
    )

    return results_df


if __name__ == "__main__":
    results = run_rq3()
    print(results.to_string(index=False))
