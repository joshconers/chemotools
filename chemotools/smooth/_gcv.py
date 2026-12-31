"""Window selection for linear smoothers."""

from collections.abc import Callable

import numpy as np

_DEFAULT_MAX_WINDOW_LENGTH = 51


def _select_window(
    X: np.ndarray,
    minimum: int,
    max_window_length: int,
    score_window: Callable[[np.ndarray, int], float],
) -> int:
    n_features = X.shape[1]
    maximum = min(max_window_length, n_features)
    first_odd = minimum if minimum % 2 else minimum + 1
    windows = range(first_odd, maximum + 1, 2)
    if not windows:
        raise ValueError(
            f"No eligible odd window length between {minimum} and {maximum} "
            f"(n_features={n_features})."
        )

    # A common scale avoids overflow when squaring residuals.
    scale = np.max(np.abs(X))
    if scale > 0:
        X = X / scale

    best_window = None
    best_score = np.inf
    for window in windows:
        score = score_window(X, window)
        if score < best_score:
            best_score = score
            best_window = window

    if best_window is None:
        raise ValueError("No candidate window produced a finite GCV score.")
    return best_window


def _gcv_score(X: np.ndarray, smoothed: np.ndarray, trace: float) -> float:
    residual_fraction = 1 - trace / X.shape[1]
    if residual_fraction <= np.finfo(np.float64).eps:
        return np.inf
    mse = np.mean((X - smoothed) ** 2)
    # X is scaled to unit peak. Ignore roundoff when a window reproduces X.
    if mse <= (10 * np.finfo(np.float64).eps) ** 2:
        return 0.0
    return float(mse / residual_fraction**2)
