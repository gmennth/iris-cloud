from sklearn.datasets import load_iris

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

SPECIES_FR = {
    "setosa": "Iris setosa",
    "versicolor": "Iris versicolor",
    "virginica": "Iris virginica"
}


def load_data():
    """Retourne les mesures des fleurs et leurs especes."""

    iris = load_iris(as_frame=True)

    X = iris.data[FEATURES]

    y = iris.target.map(dict(enumerate(iris.target_names)))

    return X, y