from xgboost import XGBClassifier

def create_model():
    
    return XGBClassifier(random_state=20, eval_metric="aucpr")
