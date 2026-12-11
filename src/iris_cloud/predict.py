import joblib
import pandas as pd

from iris_cloud.data import FEATURES
from iris_cloud.train import MODEL_PATH, train


def load_model():
    """Charge le modele ou l'entraine s'il n'existe pas."""

    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    model, _ = train(save=False)

    return model


def predict(model, sepal_length, sepal_width,
            petal_length, petal_width):

    row = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURES
    )

    proba = model.predict_proba(row)[0]

    probas = dict(
        zip(model.classes_, (float(p) for p in proba))
    )

    return max(probas, key=probas.get), probas