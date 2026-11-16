import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from models.logistic_regression import create_model as create_lr
from models.random_forest import create_model as create_rf
from models.xgboost import create_model as create_xgb
from models.mlp import create_model as create_mlp

from utils.preprocessing import (
    load_and_split_dataset,
    create_model_pipeline,
    RANDOM_STATE
)

from utils.tuning import (
    lr_params,
    rf_params,
    xgb_params,
    mlp_params
)

from utils.evaluation import evaluate_model

N_ITER = 30
N_SPLITS = 5


def run_rq1():
    (X_train, X_val, X_test, y_train, y_val, y_test) = load_and_split_dataset()

    models = {
        "Logistic Regression": (create_lr, lr_params, True),
        "Random Forest": (create_rf, rf_params, False),
        "XGBoost": (create_xgb, xgb_params, False),
        "MLP": (create_mlp, mlp_params, True)}

    # same CV folds for every model and variant
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    scoring = { "roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1" }

    results = []

    # Compare models with and without PageValues
    for include_page_values in [True, False]:

        variant = ("With PageValues" if include_page_values else "Without PageValues")

        for name, (model_pipe, params, scale) in models.items():
            print(f"\nTraining {name}...")

            model = model_pipe()
            pipeline = create_model_pipeline(model, X_train, scale_numerical=scale,
                                             include_page_values=include_page_values)

            # TODO make sure random search is correct
            search = RandomizedSearchCV(estimator=pipeline, param_distributions=params, n_iter=N_ITER,
                scoring=scoring, refit="pr_auc", cv=cv, random_state=RANDOM_STATE, verbose=1)

            search.fit(X_train, y_train)

            best_model = search.best_estimator_

            test_results = evaluate_model(best_model, X_test, y_test)

            results.append({
                "Model": name,
                "Variant": variant,
                "Best CV PR-AUC": search.best_score_,
                "Test ROC-AUC": test_results["ROC-AUC"],
                "Test PR-AUC": test_results["PR-AUC"],
                "Test F1": test_results["F1"],
                "Best Parameters": search.best_params_
            })

            #print("Test results:", test_results)

    results_df = pd.DataFrame(results)

    print("\nRQ finished running:")
    print(results_df.to_string(index=False))

    return results_df


if __name__ == "__main__":
    results = run_rq1()
