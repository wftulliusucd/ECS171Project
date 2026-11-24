from scipy.stats import loguniform, randint, uniform

# TODO choose proper hyperparams


# Logistic Regression
lr_params = {
    "model__C": loguniform(0.001, 100),
    "model__class_weight": [None, "balanced"],
    "model__max_iter": [500]
}

# Random Forest
rf_params = {
    "model__n_estimators": randint(100, 500),
    "model__max_depth": [None, 5, 10, 20, 30],
    "model__min_samples_split": randint(2, 20),
    "model__min_samples_leaf": randint(1, 10),
    "model__max_features": ["sqrt", "log2", None],
    "model__class_weight": [None, "balanced", "balanced_subsample"]
}

# XGBoost
xgb_params = {
    "model__n_estimators": randint(100, 500),
    "model__learning_rate": loguniform(0.01, 0.3),
    "model__max_depth": randint(2, 10),
    "model__min_child_weight": loguniform(0.5, 10),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    #"model__scale_pos_weight": [1, 2, 5, 10]
}

# MLP
mlp_params = {
    "model__hidden_layer_sizes": [
        (32,), (64,), (100,),
        (64, 32), (128, 64)
    ],
    "model__activation": ["relu", "tanh"],
    "model__alpha": loguniform(0.00001, 0.1),
    "model__learning_rate_init": loguniform(0.0001, 0.01),
    "model__max_iter": [500]
}
