"""24-hour-ahead electricity forecast from weather plus recent meter history."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import HISTORY, WEATHER


def fit_predict(train, target, use_history=True, quantile=None):
    cols = WEATHER + (HISTORY if use_history else [])
    train = train[train["kwh"].notna()]
    # The house changed around late 2024, so recent data counts more (1-year half-life).
    age = (train.index[-1] - train.index).days.to_numpy()
    loss = {} if quantile is None else {"loss": "quantile", "quantile": quantile}
    m = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.03, min_samples_leaf=80, l2_regularization=5,
        random_state=0, **loss)
    m.fit(train[cols], train["kwh"], sample_weight=0.5 ** (age / 365))
    return np.clip(m.predict(target[cols]), 0, None)
