import pandas as pd
import numpy as np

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
from sklearn.inspection import permutation_importance

NOISE_FEATURES =  10
N_ITER = 30
N_SPLITS = 5
REMOVAL_LEVELS =  [10]

models = {"Logistic Regression": (create_lr, lr_params, True),
        "Random Forest": (create_rf, rf_params, False),
        "XGBoost": (create_xgb, xgb_params, False),
        "MLP": (create_mlp, mlp_params, True) }

# Add random Gaussian uninformative features
def add_noise_features(X, n_noise_features, rng):
    X_noisy = X.copy()

    for i in range(n_noise_features):
        X_noisy[f"noise_{i}"] = rng.normal(
            loc=0,
            scale=1,
            size=len(X_noisy)
        )

    return X_noisy

# Part 1 of RQ2
def run_noise_experiment():

    (X_train, X_val, X_test,y_train, y_val, y_test) = load_and_split_dataset()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc","pr_auc": "average_precision","f1": "f1"}

    results = []

    # Keep random state the same
    rng = np.random.default_rng(RANDOM_STATE)

    print(f"\nTesting {NOISE_FEATURES} noise features...")
    X_train_noisy = add_noise_features(X_train, NOISE_FEATURES, rng)
    X_val_noisy = add_noise_features(X_val, NOISE_FEATURES, rng)
    X_test_noisy = add_noise_features(X_test, NOISE_FEATURES, rng)

    for name, (model_pipe, params, scale) in models.items():
        print(f"\nTraining {name}...")
        model = model_pipe()
        pipeline = create_model_pipeline(model,X_train_noisy,scale_numerical=scale,include_page_values=True)

        search = RandomizedSearchCV(estimator=pipeline,param_distributions=params, n_iter=N_ITER,
                                    scoring=scoring,refit="pr_auc",cv=cv,random_state=RANDOM_STATE,verbose=1,n_jobs=-2)

        search.fit(X_train_noisy, y_train)
        best_model = search.best_estimator_
        test_results = evaluate_model(best_model,X_test_noisy,y_test)

        results.append({
                "Model": name,
                "Noise Features": NOISE_FEATURES,
                "Best CV PR-AUC": search.best_score_,
                "Test ROC-AUC": test_results["ROC-AUC"],
                "Test PR-AUC": test_results["PR-AUC"],
                "Test F1": test_results["F1"],
                "Best Parameters": search.best_params_
            })

    results_df = pd.DataFrame(results)

    #print("\nAdded Noise Completed:")
    #print(results_df.to_string(index=False))

    return results_df

#using pr-auc
def calculate_feature_importance(X_train, y_train,X_val,y_val,model_factory,scale):

    model = model_factory()

    pipeline = create_model_pipeline(model,X_train,scale_numerical=scale,include_page_values=True)

    # train reference model using default hyperparameters.
    pipeline.fit(X_train, y_train)

    importance = permutation_importance(pipeline, X_val, y_val,scoring="average_precision",
        n_repeats=10, random_state=RANDOM_STATE, n_jobs=-2)

    importance_df = pd.DataFrame({
        "Feature": X_val.columns,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std
    })

    return importance_df

# average among all models
def get_shared_feature_ranking(X_train, y_train, X_val, y_val):
    all_ranks = []

    for name, (model_factory, params, scale) in models.items():
        print(f"\nCalculating feature importance: {name}")
        importance_df = calculate_feature_importance(X_train,y_train,X_val,y_val,model_factory,scale)

        # Rank 1 = least important feature
        importance_df["Rank"] = importance_df["Importance"].rank(method="average", ascending=True)

        all_ranks.append(importance_df[["Feature", "Rank"]].set_index("Feature").rename(columns={"Rank": name}))

    combined_ranks = pd.concat(all_ranks,axis=1)

    combined_ranks["Average Rank"] = (combined_ranks.mean(axis=1))

    combined_ranks = combined_ranks.sort_values("Average Rank",ascending=True)

    #print("\nShared feature ranking:")
    #print(combined_ranks.to_string())

    return combined_ranks

# remove n least important 
def remove_least_important_features(X_train,X_test,feature_ranking,n_remove):

    features_to_remove = (feature_ranking.index[:n_remove].tolist())

    X_train_reduced = X_train.drop(columns=features_to_remove)

    X_test_reduced = X_test.drop(columns=features_to_remove)

    return (X_train_reduced,X_test_reduced,features_to_remove)

# part 2 RQ2
def run_feature_removal_experiment():

    (X_train, X_val, X_test, y_train, y_val, y_test) = load_and_split_dataset()

    cv = StratifiedKFold(n_splits=N_SPLITS,shuffle=True,random_state=RANDOM_STATE)

    scoring = {"roc_auc": "roc_auc","pr_auc": "average_precision","f1": "f1"}

    results = []

    # Calculate the shared ranking only once.
    feature_ranking = get_shared_feature_ranking(X_train,y_train,X_val,y_val)

    for n_remove in REMOVAL_LEVELS:
        print(f"\nRemoving {n_remove} features...")

        (X_train_reduced, X_test_reduced, removed_features) = remove_least_important_features(
            X_train, X_test, feature_ranking, n_remove)

        for name, (model_factory, params, scale) in models.items():

            print(f"\nTraining {name}...")

            model = model_factory()

            pipeline = create_model_pipeline(model, X_train_reduced, scale_numerical=scale, include_page_values=True)

            search = RandomizedSearchCV(estimator=pipeline,param_distributions=params,n_iter=N_ITER,
                                        scoring=scoring,refit="pr_auc",cv=cv,random_state=RANDOM_STATE, verbose=1,n_jobs=-2)

            search.fit(X_train_reduced, y_train)
            best_model = search.best_estimator_

            test_results = evaluate_model(best_model,X_test_reduced,y_test)

            results.append({
                "Model": name,
                "Features Removed": n_remove,
                "Removed Features": removed_features,
                "Best CV PR-AUC": search.best_score_,
                "Test ROC-AUC": test_results["ROC-AUC"],
                "Test PR-AUC": test_results["PR-AUC"],
                "Test F1": test_results["F1"],
                "Best Parameters": search.best_params_
            })

    results_df = pd.DataFrame(results)

    #print("\nFeature removal experiment completed:")
    #print(results_df.to_string(index=False))

    return results_df