"""
The :mod:`chemotools.smooth._mean_filter` module implements
the Mean Filter (MF) transformation.
"""

# Authors: Pau Cabaneros
# License: MIT

from numbers import Integral
from typing import Literal

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from chemotools._deprecation import (
    DEPRECATED_PARAMETER,
    deprecated_parameter_constraint,
    resolve_renamed_parameter,
)
from chemotools._doc_mixin import DocLinkMixin

from ._gcv import _DEFAULT_MAX_WINDOW_LENGTH, _gcv_score, _select_window


class MeanFilter(DocLinkMixin, TransformerMixin, OneToOneFeatureMixin, BaseEstimator):
    """
    A transformer that calculates the mean filter of the input data.

    Parameters
    ----------
    window_length : int or "auto", default=3
        A positive window length. With "auto", fit selects one window across
        the training spectra by generalized cross-validation (GCV).

    mode : str, optional, default="nearest"
        The mode to use for the mean filter. Can be "nearest", "constant", "reflect",
        "wrap" or "mirror". Default is "nearest".

    window_size : int, optional
        Deprecated alias for ``window_length``.

    max_window_length : int, default=51
        Upper bound for automatic selection. Only odd lengths from 3 up to
        the smaller of this bound and the spectrum length are considered.
        Equal scores favor the shorter window.

    Attributes
    ----------
    n_features_in_ : int
        The number of features in the training data.

    window_length_ : int
        The window length used to transform spectra after fitting.

    Examples
    --------
    >>> from chemotools.smooth import MeanFilter
    >>> X = [[0., 1., 2., 4., 2., 1., 0.]]
    >>> mf = MeanFilter(window_length="auto").fit(X)
    >>> mf.window_length_
    3
    >>> X_smoothed = mf.transform(X)
    """

    _parameter_constraints: dict = {
        "window_length": [
            Interval(Integral, 1, None, closed="left"),
            StrOptions({"auto"}),
        ],
        "max_window_length": [Interval(Integral, 3, None, closed="left")],
        "mode": [StrOptions({"nearest", "constant", "reflect", "wrap", "mirror"})],
        "window_size": [
            Interval(Integral, 3, None, closed="left"),
            deprecated_parameter_constraint(),
        ],
    }

    def __init__(
        self,
        window_length: int | Literal["auto"] = 3,
        mode: Literal["nearest", "constant", "reflect", "wrap", "mirror"] = "nearest",
        window_size=DEPRECATED_PARAMETER,
        *,
        max_window_length: int = _DEFAULT_MAX_WINDOW_LENGTH,
    ) -> None:
        self.window_length = window_length
        self.window_size = window_size
        self.mode = mode
        self.max_window_length = max_window_length

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self.__dict__.setdefault("max_window_length", _DEFAULT_MAX_WINDOW_LENGTH)

    def fit(self, X: np.ndarray, y=None) -> "MeanFilter":
        """
        Fit the transformer to the input data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            The input data to fit the transformer to.

        y : None
            Ignored to align with API.

        Returns
        -------
        self : MeanFilter
            The fitted transformer.
        """
        self.__dict__.pop("window_length_", None)
        self._validate_params()

        # Check that X is a 2D array and has only finite values
        X = validate_data(
            self, X, y="no_validation", ensure_2d=True, reset=True, dtype=np.float64
        )

        window_length = resolve_renamed_parameter(
            new_name="window_length",
            new_value=self.window_length,
            new_default=3,
            old_name="window_size",
            old_value=self.window_size,
        )

        if window_length == "auto":
            window_length = _select_window(
                X, 3, self.max_window_length, self._score_window
            )
        self.window_length_ = window_length
        return self

    def _score_window(self, X: np.ndarray, window: int) -> float:
        half = window // 2
        diagonal_hits = X.shape[1]
        # Count extra copies of each channel in its own padded window.
        if self.mode == "nearest":
            diagonal_hits += 2 * half
        elif self.mode == "mirror":
            diagonal_hits += 2 * (half // 2)
        elif self.mode == "reflect":
            diagonal_hits += 2 * ((half + 1) // 2)

        smoothed = uniform_filter1d(X, size=window, mode=self.mode, axis=1)
        return _gcv_score(X, smoothed, diagonal_hits / window)

    def transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """
        Transform the input data by calculating the mean filter.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            The input data to transform.

        y : None
            Ignored to align with API.

        Returns
        -------
        X_transformed : np.ndarray of shape (n_samples, n_features)
            The transformed data.
        """
        # Check that the estimator is fitted
        check_is_fitted(self, "window_length_")

        # Check that X is a 2D array and has only finite values
        X_ = validate_data(
            self,
            X,
            y="no_validation",
            ensure_2d=True,
            copy=True,
            reset=False,
            dtype=np.float64,
        )

        # Mean filter the data
        X_ = uniform_filter1d(X_, size=self.window_length_, mode=self.mode, axis=1)
        return X_
