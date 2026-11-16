from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score
)

F1_THRESHOLD = 0.5

def evaluate_model(model, X_test, y_test):

    y_prob = model.predict_proba(X_test)[:, 1]

    y_pred = (y_prob >= F1_THRESHOLD).astype(int)

    results = {
      "ROC-AUC": roc_auc_score(y_test, y_prob),
      "PR-AUC": average_precision_score(y_test, y_prob),
      "F1": f1_score(y_test, y_pred, zero_division=0),
      "Precision": precision_score(y_test, y_pred, zero_division=0),
      "Recall": recall_score(y_test, y_pred, zero_division=0)
    }

    return results