from sklearn.neural_network import MLPClassifier

def create_model():
    return MLPClassifier(max_iter=500, early_stopping=True, random_state=20)
