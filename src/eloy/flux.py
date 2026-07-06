"""
Differential photometry and flux optimization routines.

This module provides functions for computing differential fluxes,
optimizing comparison star weights, and selecting optimal flux indices.

High-level strategy
--------------------
Ground-based time-series photometry is dominated by *systematics*: shared,
non-astrophysical signals (transparency variations, airmass, seeing,
tracking, ...) that affect every star in a field in a correlated way. The
classic way to remove them is *differential photometry*: dividing the flux
of a target star by a reference ("comparison") light curve built from other
stars in the same field, so that the shared systematics cancel out while any
signal specific to the target (e.g. a transit, a pulsation) survives.

The functions in this module implement that idea as a small pipeline, each
step refining the previous one:

1. **Normalization** (`diff` with ``weights=None``): every star's flux is
   divided by its own temporal mean, so that all light curves are expressed
   as relative flux around 1.0 and can be combined/compared directly.

2. **Optimal ensemble weighting** (`weights`, `diff` with ``weights``): not
   all comparison stars are equally trustworthy (some are intrinsically
   variable, fainter/noisier, saturated, etc.). Rather than picking
   comparison stars by hand, `weights` implements the iterative algorithm of
   `Broeg, Fernandez & Ferrer (2005) <https://en.wikipedia.org/wiki/Differential_photometry>`_:
   each star is given a weight inversely proportional to its scatter, an
   artificial "ensemble" comparison star is built as the weighted average of
   *all other* stars, every star is divided by it, the weights are
   recomputed from the resulting (lower-noise) residual light curves, and
   this is repeated until the weights stop changing. Noisy/variable stars
   naturally end up down-weighted, without needing to know in advance which
   stars are good comparisons. `diff` performs the actual "divide by the
   weighted average of *every other* star" step (a target star is never
   allowed to appear in its own comparison ensemble).

3. **Comparison-set trimming** (`auto_diff_1d`, `auto_diff`): the Broeg
   weights are continuous and never exactly zero, so in practice every star
   contributes at least a little to the ensemble, including noisy ones that
   dilute it. `auto_diff_1d` re-ranks stars by their Broeg weight (best
   comparison stars first) and greedily grows the comparison ensemble one
   star at a time, from best to worst, monitoring the (binned) white noise
   of the target's resulting differential light curve. As soon as adding
   the next-best star stops reducing that noise, the search stops and the
   ensemble is truncated there. This turns the continuous Broeg weighting
   into a "use only the top-K comparison stars" strategy, where K is chosen
   automatically per target. `auto_diff` simply applies this per aperture
   when the input flux array has an extra aperture dimension.

4. **Aperture selection** (`optimal_flux`): aperture photometry is usually
   run with several candidate aperture radii per star. `optimal_flux` picks,
   for a given (already differential) target light curve, which aperture
   yields the lowest-noise result, after jointly sigma-clipping outlier data
   points across all apertures so that a single bad frame does not bias the
   comparison. The noise is deliberately measured on short timescales
   (binned standard deviation, standard deviation of successive differences,
   or mean absolute successive difference) rather than the overall standard
   deviation, so that real astrophysical signal (e.g. a transit) is not
   mistaken for noise and penalized.
"""

import numpy as np
from eloy import utils


def weights(
    fluxes: np.ndarray, tolerance: float = 1e-3, max_iteration: int = 200, bins: int = 5
):
    """
    Returns the weights computed using Broeg 2005.

    Parameters
    ----------
    fluxes : np.ndarray
        Fluxes matrix with dimensions (star, flux) or (aperture, star, flux).
    tolerance : float, optional
        Minimum standard deviation of weights difference to attain (weights are stable).
    max_iteration : int, optional
        Maximum number of iterations to compute weights.
    bins : int, optional
        Binning size (in number of points) to compute the white noise.

    Returns
    -------
    np.ndarray
        Broeg weights.

    Notes
    -----
    The convergence test (``evolution > tolerance``) compares two scalars, so
    this function only converges correctly for a genuinely 2D ``(star,
    flux)`` input. Multi-aperture ``(aperture, star, flux)`` inputs are
    *not* iterated over here (that would make ``evolution`` an array and
    break the ``while`` condition); apertures are instead handled one at a
    time by the callers `auto_diff`/`auto_diff_1d`.
    """

    # Normalize each star's flux by its own mean, so every light curve is
    # expressed as a relative flux centered on 1.0 and can be compared
    # star-to-star regardless of absolute brightness.
    dfluxes = fluxes / np.expand_dims(np.nanmean(fluxes, -1), -1)

    def weight_function(fluxes):
        # Broeg weights are inversely proportional to the scatter of the
        # (differential) light curve: noisier/more variable stars get a
        # smaller weight and therefore contribute less to the ensemble.
        return 1 / np.std(fluxes, axis=-1)

    i = 0
    evolution = 1e25  # sentinel: guarantees the loop runs at least once
    lcs = None
    weights = None
    # Weights from the previous iteration, used to measure convergence.
    # Same shape as the "collapsed" (star,) or (aperture, star) axes.
    last_weights = np.zeros(dfluxes.shape[0 : len(dfluxes.shape) - 1])

    # Broeg 2004 algorithm to find weights of comp stars
    # --------------------------------------------------
    while evolution > tolerance and i < max_iteration:
        if i == 0:
            # First pass: no ensemble light curve exists yet, so the initial
            # weights are computed directly from the raw normalized fluxes.
            weights = weight_function(dfluxes)
            # Remember which stars are degenerate (e.g. constant flux -> std
            # == 0 -> weight is +inf, or all-NaN -> weight is NaN) so they
            # can be forced to zero weight once and for all at the end.
            mask = np.where(~np.isfinite(weights))
        else:
            # Subsequent passes: recompute weights from the *differential*
            # light curves (`lcs`) produced with the previous weights.
            # This is preferred over the raw fluxes because it optimizes on
            # the white (uncorrelated) noise left after removing the shared
            # systematics, rather than on the total (red + white) noise.
            weights = weight_function(lcs)

        # Sanitize non-finite weights (e.g. from a star with zero scatter)
        # so they don't propagate NaNs/Infs into the ensemble computation.
        weights[~np.isfinite(weights)] = 0

        # Convergence metric: how much the (mean) weight has moved since
        # the last iteration. Once this stabilizes below `tolerance`, the
        # weights are considered converged.
        evolution = np.abs(
            np.nanmean(weights, axis=-1) - np.nanmean(last_weights, axis=-1)
        )

        last_weights = weights
        # Rebuild the differential light curves with the newly updated
        # weights; these are what next iteration's weights will be based on.
        lcs = diff(dfluxes, weights=weights)

        i += 1

    # Force the originally-degenerate stars (identified on the very first
    # pass) back to zero weight, in case later iterations gave them a
    # spuriously finite value. `weights` here carries the extra leading
    # singleton axis introduced by `diff` (see its docstring), which is why
    # indexing/returning uses `weights[0, ...]` / `weights[0]` to drop it.
    weights[0, mask] = 0

    return weights[0]


def diff(fluxes: np.ndarray, weights: np.ndarray = None):
    """
    Returns differential fluxes.

    If weights are specified, they are used to produce an artificial light curve by which all flux are differentiated (see Broeg 2005).

    Parameters
    ----------
    fluxes : np.ndarray
        Fluxes matrix with dimensions (star, flux) or (aperture, star, flux).
    weights : np.ndarray, optional
        Weights matrix with dimensions (star) or (aperture, star).

    Returns
    -------
    np.ndarray
        Differential fluxes if weights is provided, else normalized fluxes.

    Notes
    -----
    When ``weights`` is provided, the leave-one-out matrix `sub` is built
    with an extra leading axis (``np.expand_dims(..., 0)``) so that the same
    code works whether ``fluxes``/``weights`` carry an explicit aperture
    axis or not. A side effect is that when the inputs are 2D (no aperture
    axis), the returned array picks up an extra leading singleton axis of
    size 1 through numpy's matmul broadcasting (e.g. shape ``(1, star,
    flux)`` instead of ``(star, flux)``). Callers that rely on this (such as
    `weights` and `auto_diff_1d`) account for it explicitly.
    """
    # Normalize every star's flux by its own temporal mean -> relative flux
    # around 1.0. This is the "plain" (non-differential) output when no
    # weights are given.
    diff_fluxes = fluxes / np.expand_dims(np.nanmean(fluxes, -1), -1)
    if weights is not None:
        # Leave-one-out selector: an (nstar, nstar) matrix of ones with a
        # zero diagonal. Row i, dotted with a stack of per-star values,
        # sums the values of every star *except* i -- this is what
        # guarantees a target star never appears in its own comparison
        # ensemble. The extra leading axis lets this broadcast against
        # either a 2D or 3D (aperture, star, flux) fluxes array.
        sub = np.expand_dims((~np.eye(fluxes.shape[-2]).astype(bool)).astype(int), 0)

        # Each star's normalized flux scaled by its own Broeg weight.
        weighted_fluxes = diff_fluxes * np.expand_dims(weights, -1)

        # see broeg 2005
        # For each star i: sum, over every other star j != i, of
        # weight_j * dflux_j -- this is the numerator of the weighted-average
        # "artificial" comparison ensemble specific to star i.
        # Denominator: sum, over every other star j != i, of weight_j --
        # normalizes the numerator into a proper weighted average.
        artificial_light_curve = (sub @ weighted_fluxes) / np.expand_dims(
            weights @ sub[0], -1
        )
        # Divide every star's normalized flux by its own tailored artificial
        # comparison star: this is the actual differential photometry step,
        # canceling out systematics common to the ensemble.
        diff_fluxes = diff_fluxes / artificial_light_curve
    return diff_fluxes


def auto_diff_1d(fluxes, i=None):
    """
    Automatically compute differential fluxes and optimal weights for 1D flux array.

    Parameters
    ----------
    fluxes : np.ndarray
        Fluxes array.
    i : int or None, optional
        Index of the target star.

    Returns
    -------
    tuple
        Tuple (differential fluxes, weights).
    """
    # Normalize by each star's own mean, as in `diff`/`weights`.
    dfluxes = fluxes / np.expand_dims(np.nanmean(fluxes, -1), -1)
    # Continuous Broeg weights for every star (2D (star, flux) input only,
    # see `weights`'s Notes).
    w = weights(dfluxes)

    if i is not None:
        # Rank comparison-star candidates from most to least trustworthy
        # (descending Broeg weight).
        idxs = np.argsort(w)[::-1]
        # Callable estimating white noise as the mean standard deviation
        # within short bins, robust to slower (red) residual trends.
        white_noise = utils.binned_nanstd(dfluxes)
        last_white_noise = 1e10  # sentinel: worse than any real value

        def best_weights(j):
            # Keep only the top-j ranked comparison stars (by weight),
            # zeroing out the rest, and always exclude the target star
            # itself from its own comparison ensemble.
            _w = w.copy()
            _w[idxs[j::]] = 0.0
            _w[i] = 0.0
            return _w

        # Greedily grow the comparison ensemble, best star first, stopping
        # as soon as adding the next star stops helping the target's noise.
        for j in range(w.shape[-1]):
            _w = best_weights(j)
            _df = diff(dfluxes, _w)
            # `_df` carries the extra leading singleton axis described in
            # `diff`'s Notes; select the target star's white noise and
            # unwrap that axis with the trailing [0].
            _white_noise = np.take(white_noise(_df), i, axis=-1)[0]
            if not np.isfinite(_white_noise):
                # Happens e.g. for j == 0 when no comparison star is
                # included yet (division by a degenerate/zero ensemble).
                continue
            if _white_noise < last_white_noise:
                # Still improving: keep growing the ensemble.
                last_white_noise = _white_noise
            else:
                # Adding this (lower-ranked, noisier) comparison star made
                # things worse: stop here, the previous count was better.
                break

        # Rebuild the weights using the best ensemble size found (one step
        # back from the count that first failed to improve, or from the
        # count that stopped the loop early).
        w = best_weights(j - 1)

    # Final differential fluxes computed with the (possibly trimmed)
    # weights; reshape guards against the extra singleton axis from `diff`.
    df = diff(dfluxes, w)

    return df.reshape(fluxes.shape), w


def auto_diff(fluxes: np.array, i: int = None):
    """
    Automatically compute differential fluxes and optimal weights for 2D or 3D flux array.

    Parameters
    ----------
    fluxes : np.ndarray
        Fluxes array.
    i : int or None, optional
        Index of the target star.

    Returns
    -------
    tuple or tuple of arrays
        Differential fluxes and weights.
    """
    if fluxes.ndim == 3:
        # `weights`/`auto_diff_1d` only handle a single 2D (star, flux)
        # matrix at a time (see `weights`'s Notes), so a 3D
        # (aperture, star, flux) input is processed one aperture-slice `f`
        # at a time here, and the per-aperture results are stacked back up.
        auto_diffs = [auto_diff_1d(f, i) for f in fluxes]
        w = [a[1] for a in auto_diffs]
        fluxes = np.array([a[0] for a in auto_diffs])
        return fluxes, np.array(w)
    else:
        # Already a single 2D (star, flux) matrix: no aperture looping needed.
        return auto_diff_1d(fluxes, i)


def optimal_flux(diff_fluxes, method="stddiff", sigma=4):
    """
    Select the optimal flux index based on a given criterion.

    Parameters
    ----------
    diff_fluxes : np.ndarray
        Differential fluxes array.
    method : str, optional
        Criterion method: "binned", "stddiff", or "stability".
    sigma : float, optional
        Sigma clipping threshold.

    Returns
    -------
    int
        Index of the optimal flux.
    """
    fluxes = diff_fluxes.copy()
    # Joint sigma-clipping across all candidate fluxes (e.g. all apertures):
    # for every data point, check whether it lies within `sigma` standard
    # deviations of the median for *every* candidate (np.all(..., axis=0)).
    # Points failing this for any candidate are dropped from all of them
    # (fancy-indexing the last axis), so a single bad frame (cloud, cosmic
    # ray, tracking glitch) does not bias the noise comparison between
    # candidates.
    fluxes = fluxes[
        ...,
        np.all(
            (fluxes - np.median(fluxes, 1)[..., None])
            < sigma * np.std(fluxes, 1)[..., None],
            0,
        ),
    ]
    if method == "binned":
        # Mean standard deviation within short bins: a proxy for white
        # (uncorrelated, short-timescale) noise that ignores slower trends.
        white_noise = utils.binned_nanstd(fluxes)
        criterion = white_noise(fluxes)
    elif method == "stddiff":
        # Standard deviation of successive differences: also mostly
        # sensitive to point-to-point (high-frequency) scatter.
        criterion = utils.std_diff_metric(fluxes)
    elif method == "stability":
        # Mean absolute successive difference: another simple point-to-point
        # smoothness/stability proxy.
        criterion = utils.stability_aperture(fluxes)
    else:
        raise ValueError("{} is not a valid method".format(method))

    # Lower noise/criterion value wins: pick that candidate's index.
    i = np.argmin(criterion)
    return i
