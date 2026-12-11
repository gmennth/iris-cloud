from pathlib import Path

import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iris_cloud.data import load_data


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "iris_model.joblib"


def train(save: bool = True):

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500)
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(
        y_test,
        model.predict(X_test)
    )

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)

    return model, accuracy


if __name__ == "__main__":

    _, acc = train()

    print(
        f"Modele sauvegarde dans {MODEL_PATH} "
        f"- accuracy test : {acc:.3f}"
    )