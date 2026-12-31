import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import check_estimator

from chemotools.smooth import MeanFilter, SavitzkyGolayFilter


# Test compliance with scikit-learn
def test_compliance_mean_filter():
    # Arrange
    transformer = MeanFilter()
    # Act & Assert
    check_estimator(transformer)


# Test functionality
def test_mean_filter():
    # Arrange
    array = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    mean_filter = MeanFilter(window_length=2)

    # Act
    array_corrected = mean_filter.fit_transform(array)

    # Assert
    assert np.allclose(array_corrected[0], [1, 1.5, 2.5, 3.5, 4.5], atol=1e-8)


def test_mean_filter_snapshot_current_behavior():
    """Snapshot test to lock current transform output for nearest mode."""
    # Arrange
    mf = MeanFilter(window_length=3, mode="nearest")
    X = np.array(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    expected = np.array(
        [
            [0.333333333333, 1.0, 2.0, 3.0, 4.0, 4.666666666667],
            [4.666666666667, 4.0, 3.0, 2.0, 1.0, 0.333333333333],
        ],
        dtype=np.float64,
    )

    # Act
    observed = mf.fit_transform(X)

    # Assert
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-12)


# --- Deprecation tests ---
def test_mean_filter_window_size_deprecated():
    """Using the old `window_size` parameter emits a FutureWarning."""
    # Arrange
    array = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    mf = MeanFilter(window_size=3)

    # Act
    with pytest.warns(FutureWarning, match="window_size"):
        mf.fit(array)

    # Assert
    assert mf.window_length_ == 3


def test_mean_filter_window_size_conflict():
    """Passing both `window_length` and `window_size` raises ValueError."""
    # Arrange
    array = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    mf = MeanFilter(window_length=5, window_size=5)

    # Act
    with pytest.raises(ValueError) as exc_info:
        mf.fit(array)

    # Assert
    assert "Only one of" in str(exc_info.value)


@pytest.mark.parametrize("mode", ["nearest", "constant", "mirror", "reflect", "wrap"])
def test_auto_mean_filter_matches_gcv(mode):
    X = np.random.default_rng(42).normal(size=(4, 9))
    mf = MeanFilter(window_length="auto", mode=mode)
    pad_mode = {"nearest": "edge", "mirror": "reflect", "reflect": "symmetric"}.get(
        mode, mode
    )
    scores = {}
    for window in (3, 5, 7, 9):
        padded = np.pad(np.eye(9), ((0, 0), (window // 2, window // 2)), mode=pad_mode)
        operator = np.lib.stride_tricks.sliding_window_view(
            padded, window, axis=1
        ).mean(axis=-1)
        scores[window] = (
            np.mean((X - X @ operator) ** 2) / (1 - np.trace(operator) / 9) ** 2
        )
        assert mf._score_window(X, window) == pytest.approx(scores[window])

    assert mf.fit(X).window_length_ == min(scores, key=scores.__getitem__)


def test_auto_mean_filter_reuses_fitted_window():
    X = np.random.default_rng(0).normal(size=(4, 9))
    assert MeanFilter(window_length="auto").fit(X).window_length_ == 9
    mf = MeanFilter(window_length="auto", max_window_length=6).fit(X)
    assert mf.window_length == "auto"
    assert mf.window_length_ == 5
    new = np.arange(9.0)[None, :]
    np.testing.assert_allclose(mf.transform(new), MeanFilter(5).fit_transform(new))


def test_auto_mean_filter_refit():
    mf = MeanFilter(window_length="auto").fit(np.zeros((2, 9)))
    assert mf.window_length_ == 3
    with pytest.raises(ValueError, match="No eligible odd window"):
        mf.fit(np.zeros((2, 2)))
    assert not hasattr(mf, "window_length_")


def test_mean_filter_legacy_state():
    state = MeanFilter(2).__getstate__()
    del state["max_window_length"]
    mf = MeanFilter.__new__(MeanFilter)
    mf.__setstate__(state)
    assert mf.get_params()["max_window_length"] == 51
    assert mf.fit([[1.0, 2.0]]).window_length_ == 2


@pytest.mark.parametrize("mode", ["nearest", "constant", "mirror", "wrap"])
def test_auto_mean_matches_degree_zero_savgol(mode):
    X = np.random.default_rng(42).normal(size=(5, 21))
    mean = MeanFilter(window_length="auto", mode=mode).fit(X)
    sg = SavitzkyGolayFilter(window_length="auto", polyorder=0, mode=mode).fit(X)

    assert mean.window_length_ == sg.window_length_
    np.testing.assert_allclose(mean.transform(X), sg.transform(X), atol=1e-12)


@pytest.mark.parametrize("filter_class", [MeanFilter, SavitzkyGolayFilter])
def test_auto_window_failed_refit(filter_class):
    X = np.ones((1, 9))
    transformer = filter_class(window_length="auto").fit(X)
    with pytest.raises(ValueError, match="NaN"):
        transformer.fit(X * np.nan)
    with pytest.raises(NotFittedError):
        transformer.transform(X)


@pytest.mark.parametrize(
    "mf", [MeanFilter("auto"), SavitzkyGolayFilter("auto", polyorder=0)]
)
def test_auto_window_distinguishes_small_noise_from_roundoff(mf):
    X = np.repeat([[0.3], [0.7]], 21, axis=1)
    assert mf.fit(X).window_length_ == 3
    noise = np.random.default_rng(0).normal(size=X.shape)
    expected = mf.fit(noise).window_length_
    assert expected > 3
    assert mf.fit(X + 1e-10 * noise).window_length_ == expected
