from iris_cloud.train import train
from iris_cloud.predict import load_model, predict


def test_model_accuracy():
    model, accuracy = train(save=False)

    assert accuracy >= 0.90


def test_prediction_setosa():
    model = load_model()

    prediction, probabilities = predict(
        model,
        5.1,
        3.5,
        1.4,
        0.2
    )

    assert prediction == "setosa"


def test_prediction_versicolor():
    model = load_model()

    prediction, probabilities = predict(
        model,
        6.0,
        2.9,
        4.5,
        1.5
    )

    assert prediction == "versicolor"


def test_prediction_virginica():
    model = load_model()

    prediction, probabilities = predict(
        model,
        6.5,
        3.0,
        5.8,
        2.2
    )

    assert prediction == "virginica"


def test_probabilities_sum():
    model = load_model()

    prediction, probabilities = predict(
        model,
        5.1,
        3.5,
        1.4,
        0.2
    )

    assert abs(sum(probabilities.values()) - 1.0) < 1e-6