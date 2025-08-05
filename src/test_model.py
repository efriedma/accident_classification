import numpy as np

from src.model import build_pipeline
from sklearn.naive_bayes import GaussianNB

def test_model_predict_shape():
    # toy 2-class data
    X = np.array([[0],[1],[0],[1]])
    y = np.array([0,1,0,1])
    pipe = build_pipeline(GaussianNB())
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert preds.shape == y.shape
