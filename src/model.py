from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

def build_pipeline(estimator):
    """
    Wraps an sklearn estimator with an OrdinalEncoder.
    """
    return Pipeline([
        ('encoder', OrdinalEncoder()),
        ('est',   estimator)
    ])
