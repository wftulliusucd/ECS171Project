from sklearn.neural_network import MLPClassifier

def create_model():
    return MLPClassifier(early_stopping=True, random_state=20)
