"""RP-1043 detector definitions for scaled, non-overlapping 24-step windows.

Use healthy windows alone for iforest and lstm_ae. The supervised targets for
rf and lstm are 0 for healthy and 1 for a fault. All scores increase with
suspected faults. Calibrate a separate threshold for each model and sensor set.
"""

from numbers import Integral

STEPS = 24
DETECTORS = ("lstm", "lstm_ae", "rf", "iforest")


def _check_name(name):
    if name not in DETECTORS:
        raise ValueError(f"Unknown detector {name!r}. Choose one of {DETECTORS}.")


def build_detector(name, n_features, seed=42):
    """Construct an untrained estimator. Neural builds also set the Keras seed."""
    _check_name(name)
    if isinstance(n_features, bool) or not isinstance(n_features, Integral) or n_features < 1:
        raise ValueError("n_features must be a positive integer")

    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced",
            random_state=seed, n_jobs=1,
        )
    if name == "iforest":
        from sklearn.ensemble import IsolationForest

        return IsolationForest(n_estimators=200, random_state=seed, n_jobs=1)

    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(STEPS, int(n_features)), name="sensors")
    encoded = keras.layers.LSTM(32, name="encoder")(inputs)
    code = keras.layers.Dense(8, activation="relu", name="embedding")(encoded)
    if name == "lstm":
        outputs = keras.layers.Dense(1, activation="sigmoid", name="fault")(code)
        loss = "binary_crossentropy"
    else:
        repeated = keras.layers.RepeatVector(STEPS)(code)
        decoded = keras.layers.LSTM(32, return_sequences=True, name="decoder")(repeated)
        outputs = keras.layers.Dense(int(n_features), name="reconstruction")(decoded)
        loss = "mse"
    model = keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=loss)
    return model


def features_for(name, x):
    """Keep the sequence for LSTMs. Trees receive sensor means then population SDs."""
    import numpy as np

    _check_name(name)
    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1] != STEPS or not x.size:
        raise ValueError(f"Expected nonempty windows shaped (N, {STEPS}, F), got {x.shape}")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Windows must contain finite real numbers")
    if name in ("rf", "iforest"):
        means = x.mean(axis=1, dtype=np.float64)
        stds = x.std(axis=1, dtype=np.float64)
        return np.concatenate((means, stds), axis=1)
    return x


def anomaly_scores(name, model, x):
    """Score scaled windows, returning one finite value per window in input order."""
    import numpy as np

    inputs = features_for(name, x)
    n = len(inputs)
    if name == "rf":
        classes = np.asarray(model.classes_)
        if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
            raise ValueError("Random Forest must have both binary classes 0 and 1")
        scores = model.predict_proba(inputs)[:, classes.tolist().index(1)]
    elif name == "iforest":
        scores = -model.score_samples(inputs)
    else:
        prediction = np.asarray(model.predict(inputs, verbose=0), dtype=np.float64)
        if name == "lstm_ae":
            if prediction.shape != inputs.shape:
                raise ValueError("Reconstruction shape must match the input windows")
            scores = np.mean(np.square(prediction - inputs), axis=(1, 2))
        else:
            if prediction.shape not in ((n,), (n, 1)):
                raise ValueError("Expected one fault probability per window")
            scores = prediction.reshape(n)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError("Detector must return one finite score per window")
    return scores
