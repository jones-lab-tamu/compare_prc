#!/usr/bin/env python3
"""
compare_prc_ols_features.py

Robust PRC comparison script using periodic (Fourier) regression and animal-locked inference.

This version avoids statsmodels MixedLM numerical failures, and instead uses:
  1) OLS harmonic regression (Fourier basis) to fit periodic PRC curves
  2) Animal-blocked permutation test on an integrated squared difference distance D
  3) Feature extraction from fitted PRCs:
       - max advance + CT at max advance
       - max delay + CT at max delay
       - zero crossings
       - advance area and delay area
       - peak-to-trough amplitude
       - (NEW) windowed metrics for a user-defined CT window:
            * delay_area_window = integral over W of max(-f(t),0) dt
            * mean_shift_window = (1/|W|) integral over W of f(t) dt
            * mean_delay_window = (1/|W|) integral over W of max(-f(t),0) dt
       - (NEW) delay centroid (lobe centroid):
            * Delay centroid:
                - ct_centroid_delay: circular weighted mean of CT with weights w(t)=max(-f(t),0)
                - centroid_delay_R: resultant length in [0,1]
            * Advance centroid:
                - ct_centroid_advance: circular weighted mean of CT with weights w(t)=max(f(t),0)
                - centroid_advance_R: resultant length in [0,1]

CRITICAL FIXES
- Circular treatment of CT timing features in the bootstrap output:
    * For ct_at_max_advance, ct_at_max_delay, ct_centroid_delay, and ct_centroid_advance:
        - circular mean in hours
        - shortest-arc 95% interval on [0, period)
    * For between-species timing differences (B - A), we compute wrapped differences in hours
      on (-period/2, period/2], and report mean and 95% CI of that wrapped difference.
- CT grid uses endpoint=False to avoid duplicating 0 and period.

Input table must have columns:
  Species, Animal, CT, Phase_Shift
------------------------------------------------------------
Null 2 (CT-independence) Test:
- Tests "Is phase shift systematically dependent on CT?" (vs being random noise).
- Procedure: Animal-blocked CT shuffle. For each animal, shuffle CT values among its
  observations, keeping Phase_Shift values fixed/ordered. Fit common PRC.
- Statistic: Energy E = integral f(t)^2 dt.
- P-value: One-sided (upper). If observed structure > shuffled structure, p is small.

METRIC DEFINITIONS (in terms of the fitted PRC curve f(CT))
------------------------------------------------------------

Peak and timing metrics:
- max_advance:
  Definition: largest positive phase shift anywhere on the fitted curve f(CT) (grid max).
  Interpretation: strongest advance.
- ct_at_max_advance:
  Definition: CT where max_advance occurs (argmax of f(CT) on the grid).
  Interpretation: single-point peak location.
- max_delay:
  Definition: most negative phase shift anywhere on the fitted curve f(CT) (grid min).
  Interpretation: strongest delay, reported as a negative number.
- ct_at_max_delay:
  Definition: CT where max_delay occurs (argmin of f(CT) on the grid).
  Interpretation: single-point trough location.
- peak_to_trough_amplitude:
  Definition: max(f(CT)) - min(f(CT)) on the grid.
  Interpretation: dynamic range, larger means a taller PRC.

Area (integrated magnitude) metrics:
- advance_area:
  Definition: integral over CT of max(f(CT), 0) using trapezoidal rule on the grid.
  Interpretation: total advance strength across time, not just the peak.
- delay_area:
  Definition: integral over CT of max(-f(CT), 0) using trapezoidal rule on the grid.
  Interpretation: total delay magnitude across time, not just the trough.

Zero-crossing metrics:
- zero_crossings_ct:
  Definition: CT values where f(CT) crosses 0, found by linear interpolation between grid points,
  including wrap-around from CT=period back to CT=0.
  Interpretation: boundaries between advance and delay regions.
- n_zero_crossings:
  Definition: count of zero_crossings_ct.

Centroid metrics (lobe center of mass on a circle):
- ct_centroid_advance:
  Definition: circular weighted mean of CT using weights w(CT)=max(f(CT), 0).
  Interpretation: where the bulk of the advance area sits (accounts for width and shape).
- centroid_advance_R:
  Definition: resultant length R in [0,1] from the advance weights on the circle.
  Interpretation: near 1 means concentrated in one tight CT region, lower means broad or multi-lobed.
- ct_centroid_delay:
  Definition: circular weighted mean of CT using weights w(CT)=max(-f(CT), 0).
  Interpretation: where the bulk of the delay magnitude sits.
- centroid_delay_R:
  Definition: resultant length R in [0,1] from the delay weights on the circle.
  Interpretation: same as above.

Window metrics (computed only when --delay_window_start AND --delay_window_end are provided):
- delay_area_window:
  Definition: integral over the circular window W of max(-f(CT), 0) using trapezoidal rule on the
  window grid (with unwrapping if the window crosses CT=0).
  Interpretation: delay magnitude specifically within that CT window.
- mean_shift_window:
  Definition: (1/|W|) * integral over W of f(CT), where |W| is the window length in hours.
  Interpretation: average signed phase shift in the window, net advance if positive, net delay if negative.
- mean_delay_window:
  Definition: (1/|W|) * integral over W of max(-f(CT), 0).
  Interpretation: average delay magnitude per hour in the window (ignores advances).

Peaks capture extreme responses, areas capture total response mass over time, and centroids capture
where that mass is centered on the 24-hour circle.
"""

from __future__ import annotations

import argparse
import os
import sys
import json
from typing import Tuple, Dict, List, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm


REQUIRED_COLS = ["Species", "Animal", "CT", "Phase_Shift"]


def _die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def _ensure_outdir(outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)


def _validate_and_clean(df: pd.DataFrame, period: float) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        _die(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

    df = df[REQUIRED_COLS].copy()
    df = df.dropna(subset=REQUIRED_COLS)

    df["Species"] = df["Species"].astype(str)
    df["Animal"] = df["Animal"].astype(str)

    df["CT"] = pd.to_numeric(df["CT"], errors="coerce")
    df["Phase_Shift"] = pd.to_numeric(df["Phase_Shift"], errors="coerce")
    df = df.dropna(subset=["CT", "Phase_Shift"])

    # wrap CT into [0, period)
    df["CT"] = np.mod(df["CT"].values, period)

    species_levels = sorted(df["Species"].unique().tolist())
    return df

def _fourier_terms(ct: np.ndarray, period: float, nharm: int) -> Tuple[np.ndarray, List[str]]:
    """
    Returns columns: sin(2*pi*k*ct/period), cos(2*pi*k*ct/period) for k=1..nharm
    """
    ct = np.asarray(ct, dtype=float)
    cols = []
    names = []
    for k in range(1, nharm + 1):
        ang = 2.0 * np.pi * k * ct / period
        cols.append(np.sin(ang))
        names.append(f"sin{k}")
        cols.append(np.cos(ang))
        names.append(f"cos{k}")
    X = np.column_stack(cols) if cols else np.empty((len(ct), 0), dtype=float)
    return X, names


def _build_design_matrices(
    df: pd.DataFrame,
    period: float,
    nharm: int,
    species_specific_curve: bool,
    species_levels: Optional[List[str]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    OLS fixed-effects design.
    If species_levels is None or len < 2, fits a single common curve:
      y = b0 + sum_k [a_k sin_k + c_k cos_k] + e
    Otherwise fits shared or species-specific curves using the binary indicator I(species=B).
    """
    ct = df["CT"].values.astype(float)
    y = df["Phase_Shift"].values.astype(float)

    F, fnames = _fourier_terms(ct, period=period, nharm=nharm)
    X_parts = [np.ones((len(df), 1), dtype=float)]
    names = ["Intercept"]

    # Check if we have 2-species logic
    two_species = (species_levels is not None) and (len(species_levels) >= 2)

    if two_species:
        # Standard 2-species setup
        sp = df["Species"].values.astype(str)
        # Safe lookup in case species_levels has strict list
        spB = (sp == species_levels[1]).astype(float)
        X_parts.append(spB.reshape(-1, 1))
        names.append(f"Species[{species_levels[1]}]")

    if F.shape[1] > 0:
        X_parts.append(F)
        names.extend(fnames)

    if two_species and species_specific_curve and F.shape[1] > 0:
        FX = F * spB.reshape(-1, 1)
        X_parts.append(FX)
        names.extend([f"{n}:Species[{species_levels[1]}]" for n in fnames])

    X = np.column_stack(X_parts)
    return X, y, names


def _fit_ols(X: np.ndarray, y: np.ndarray):
    model = sm.OLS(endog=y, exog=X)
    res = model.fit()
    return res


def _predict_curve(
    res,
    period: float,
    nharm: int,
    species_levels: List[str],
    species_specific_curve: bool,
    grid_ct: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Predict mean curves on a CT grid for each species, with delta-method SE and 95% CI.
    """
    fe = np.asarray(res.params)
    cov_fe = np.asarray(res.cov_params())

    curves: Dict[str, Dict[str, np.ndarray]] = {}
    for sp in species_levels:
        df_pred = pd.DataFrame(
            {
                "Species": [sp] * len(grid_ct),
                "Animal": ["_PRED_"] * len(grid_ct),
                "CT": grid_ct,
                "Phase_Shift": np.zeros_like(grid_ct, dtype=float),
            }
        )
        Xg, _, _ = _build_design_matrices(
            df_pred,
            period=period,
            nharm=nharm,
            species_specific_curve=species_specific_curve,
            species_levels=species_levels,
        )

        mean = Xg @ fe
        var = np.einsum("ij,jk,ik->i", Xg, cov_fe, Xg)
        var = np.maximum(var, 0.0)
        se = np.sqrt(var)

        ci_low = mean - 1.96 * se
        ci_high = mean + 1.96 * se

        curves[sp] = {
            "ct": grid_ct.copy(),
            "mean": mean,
            "se": se,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }
    return curves


def _integrated_sq_diff(curves: Dict[str, Dict[str, np.ndarray]], species_levels: List[str]) -> float:
    """
    D = ∫ (fB(t) - fA(t))^2 dt over the grid, trapezoidal rule.
    """
    a = species_levels[0]
    b = species_levels[1]
    ct = curves[a]["ct"]
    diff2 = (curves[b]["mean"] - curves[a]["mean"]) ** 2
    return float(np.trapz(diff2, ct))


def _wrap_hours(x: float | np.ndarray, period: float) -> float | np.ndarray:
    return np.mod(x, period)


def _wrap_diff_hours(diff: float | np.ndarray, period: float) -> float | np.ndarray:
    """
    Wrap a difference in hours into (-period/2, period/2].
    For period=24, returns in (-12, 12].
    """
    half = period / 2.0
    d = np.asarray(diff, dtype=float)
    d = (d + half) % period - half
    d = np.where(np.isclose(d, -half), half, d)
    return float(d) if np.ndim(diff) == 0 else d


def _circular_mean_hours(samples_hours: List[float], period: float) -> float:
    if len(samples_hours) == 0:
        return float("nan")
    h = _wrap_hours(np.asarray(samples_hours, dtype=float), period)
    ang = 2.0 * np.pi * h / period
    s = float(np.mean(np.sin(ang)))
    c = float(np.mean(np.cos(ang)))
    mu = float(np.arctan2(s, c))
    if mu < 0:
        mu += 2.0 * np.pi
    return float(mu * period / (2.0 * np.pi))


def _circular_shortest_arc_ci_hours(
    samples_hours: List[float], period: float, mass: float = 0.95
) -> Dict[str, float]:
    """
    Shortest-arc interval on the circle containing `mass` fraction of points.
    """
    if len(samples_hours) == 0:
        return {"start": float("nan"), "end": float("nan"), "width": float("nan")}
    h = np.sort(_wrap_hours(np.asarray(samples_hours, dtype=float), period))
    n = len(h)
    m = int(np.ceil(mass * n))
    if m < 1:
        return {"start": float("nan"), "end": float("nan"), "width": float("nan")}

    h2 = np.concatenate([h, h + period])
    best_w = float("inf")
    best_i = 0
    for i in range(0, n):
        j = i + m - 1
        w = float(h2[j] - h2[i])
        if w < best_w:
            best_w = w
            best_i = i
    start = float(h2[best_i] % period)
    end = float(h2[best_i + m - 1] % period)
    return {"start": start, "end": end, "width": float(best_w)}


def _circular_weighted_mean_and_R_hours(
    ct_hours: np.ndarray, weights: np.ndarray, period: float
) -> Tuple[float, float]:
    """
    Circular weighted mean time (in hours on [0, period)) and resultant length R in [0,1].

    Inputs:
      ct_hours: CT grid in hours
      weights: nonnegative weights, same length as ct_hours

    Returns:
      (mu_hours, R)
        mu_hours: circular weighted mean in hours on [0, period), NaN if total weight is 0
        R: resultant length, 0 diffuse or multi-lobed, 1 tightly concentrated, NaN if total weight is 0
    """
    ct_hours = np.asarray(ct_hours, dtype=float)
    w = np.asarray(weights, dtype=float)
    if ct_hours.shape != w.shape:
        raise ValueError("ct_hours and weights must have the same shape")
    wsum = float(np.sum(w))
    if not np.isfinite(wsum) or wsum <= 0.0:
        return float("nan"), float("nan")

    # Map times to angles on the circle
    h = _wrap_hours(ct_hours, period)
    ang = 2.0 * np.pi * h / period

    s = float(np.sum(w * np.sin(ang)) / wsum)
    c = float(np.sum(w * np.cos(ang)) / wsum)

    R = float(np.sqrt(s * s + c * c))
    mu = float(np.arctan2(s, c))
    if mu < 0:
        mu += 2.0 * np.pi
    mu_hours = float(mu * period / (2.0 * np.pi))
    return mu_hours, R


def _circular_summary(samples_hours: List[float], period: float) -> Dict[str, float]:
    if len(samples_hours) == 0:
        return {
            "n": 0,
            "circ_mean": float("nan"),
            "arc_start": float("nan"),
            "arc_end": float("nan"),
            "arc_width": float("nan"),
        }
    mu = _circular_mean_hours(samples_hours, period=period)
    arc = _circular_shortest_arc_ci_hours(samples_hours, period=period, mass=0.95)
    return {
        "n": int(len(samples_hours)),
        "circ_mean": float(mu),
        "arc_start": float(arc["start"]),
        "arc_end": float(arc["end"]),
        "arc_width": float(arc["width"]),
    }


def _linear_ci(samples: List[float]) -> Dict[str, float]:
    if len(samples) == 0:
        return {"n": 0, "mean": float("nan"), "ci2p5": float("nan"), "ci97p5": float("nan")}
    arr = np.asarray(samples, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "ci2p5": float(np.quantile(arr, 0.025)),
        "ci97p5": float(np.quantile(arr, 0.975)),
    }


def _find_zero_crossings(ct: np.ndarray, y: np.ndarray, period: float) -> List[float]:
    """
    Return CT values where y crosses 0 using linear interpolation.
    Includes wrap-around segment (last -> first+period), then maps into [0, period).
    """
    ct = np.asarray(ct, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(ct)
    out: List[float] = []

    for i in range(n - 1):
        y0, y1 = y[i], y[i + 1]
        if y0 == 0.0:
            out.append(float(ct[i]))
        if (y0 < 0 and y1 > 0) or (y0 > 0 and y1 < 0):
            frac = (0.0 - y0) / (y1 - y0)
            out.append(float(ct[i] + frac * (ct[i + 1] - ct[i])))

    # Wrap segment (ct[-1] -> ct[0] + period)
    # This explicitly handles the wrap-around case, satisfying the header claim.
    y0, y1 = y[-1], y[0]
    if (y0 < 0 and y1 > 0) or (y0 > 0 and y1 < 0):
        ct0 = ct[-1]
        ct1 = ct[0] + period
        frac = (0.0 - y0) / (y1 - y0)
        z = ct0 + frac * (ct1 - ct0)
        out.append(float(np.mod(z, period)))

    # Deduplicate near-equal crossings
    out_sorted = sorted(out)
    dedup: List[float] = []
    for z in out_sorted:
        if not dedup or abs(z - dedup[-1]) > 1e-3:
            dedup.append(z)
    return dedup


def _interval_mask_on_circle(ct: np.ndarray, start: float, end: float, period: float) -> np.ndarray:
    """
    Boolean mask for ct in [start, end] on a circle, allowing wrap.
    If start <= end: mask = start <= ct <= end
    If start > end:  mask = ct >= start OR ct <= end  (wrap across 0)
    """
    ct = np.asarray(ct, dtype=float)
    start = float(np.mod(start, period))
    end = float(np.mod(end, period))
    if start <= end:
        return (ct >= start) & (ct <= end)
    return (ct >= start) | (ct <= end)


def _extract_window_series_unwrapped(
    ct: np.ndarray, y: np.ndarray, start: float, end: float, period: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extract (ct_w, y_w) for a circular window, and return ct_w in a form suitable for trapz.

    Returns:
      ct_w: CT values within window, possibly "unwrapped" to be continuous if window crosses 0
      y_w: corresponding values
      win_len: window length in hours on the circle
    """
    ct = np.asarray(ct, dtype=float)
    y = np.asarray(y, dtype=float)
    start = float(np.mod(start, period))
    end = float(np.mod(end, period))
    win_len = (end - start) if start <= end else (period - start + end)
    win_len = float(win_len)

    m = _interval_mask_on_circle(ct, start, end, period=period)
    if not np.any(m):
        return np.asarray([], dtype=float), np.asarray([], dtype=float), win_len

    ct_w = ct[m].copy()
    y_w = y[m].copy()

    # If wrapping, make the low segment continuous by adding period
    if start > end:
        ct_w = np.where(ct_w <= end, ct_w + period, ct_w)
        order = np.argsort(ct_w)
        ct_w = ct_w[order]
        y_w = y_w[order]
    return ct_w, y_w, win_len





def _extract_features_from_curve(
    ct: np.ndarray,
    f: np.ndarray,
    period: float,
    delay_window_start: Optional[float] = None,
    delay_window_end: Optional[float] = None,
) -> Dict[str, Any]:
    ct = np.asarray(ct, dtype=float)
    f = np.asarray(f, dtype=float)

    idx_max = int(np.argmax(f))
    max_adv = float(f[idx_max])
    ct_max_adv = float(ct[idx_max])

    idx_min = int(np.argmin(f))
    max_del = float(f[idx_min])
    ct_max_del = float(ct[idx_min])

    amp = float(max_adv - max_del)

    adv = np.maximum(f, 0.0)
    dele = np.maximum(-f, 0.0)

    A_adv = float(np.trapz(adv, ct))
    A_del = float(np.trapz(dele, ct))

    # Centroids for advance and delay lobes (circular weighted mean CT)
    ct_centroid_delay, centroid_delay_R = _circular_weighted_mean_and_R_hours(
        ct_hours=ct, weights=dele, period=period
    )
    ct_centroid_advance, centroid_advance_R = _circular_weighted_mean_and_R_hours(
        ct_hours=ct, weights=adv, period=period
    )

    zeros = _find_zero_crossings(ct, f, period=period)

    out: Dict[str, Any] = {
        "max_advance": max_adv,
        "ct_at_max_advance": ct_max_adv,
        "max_delay": max_del,
        "ct_at_max_delay": ct_max_del,
        "peak_to_trough_amplitude": amp,
        "advance_area": A_adv,
        "delay_area": A_del,
        "zero_crossings_ct": zeros,
        "n_zero_crossings": int(len(zeros)),
        "ct_centroid_delay": float(ct_centroid_delay),
        "centroid_delay_R": float(centroid_delay_R),
        "ct_centroid_advance": float(ct_centroid_advance),
        "centroid_advance_R": float(centroid_advance_R),
    }

    # Optional window metrics for "dead zone" tests
    if delay_window_start is not None and delay_window_end is not None:
        ct_w, f_w, win_len = _extract_window_series_unwrapped(
            ct, f, delay_window_start, delay_window_end, period=period
        )
        start = float(np.mod(delay_window_start, period))
        end = float(np.mod(delay_window_end, period))
        if ct_w.size > 0:
            del_w = np.maximum(-f_w, 0.0)
            out["delay_window_start"] = float(start)
            out["delay_window_end"] = float(end)
            out["delay_window_len"] = float(win_len)
            out["delay_area_window"] = float(np.trapz(del_w, ct_w))
            out["mean_shift_window"] = float(np.trapz(f_w, ct_w) / win_len) if win_len > 0 else float("nan")
            out["mean_delay_window"] = float(np.trapz(del_w, ct_w) / win_len) if win_len > 0 else float("nan")
        else:
            out["delay_window_start"] = float(start)
            out["delay_window_end"] = float(end)
            out["delay_window_len"] = float("nan")
            out["delay_area_window"] = float("nan")
            out["mean_shift_window"] = float("nan")
            out["mean_delay_window"] = float("nan")

    return out


def _animal_blocked_permutation_pvalue(
    df: pd.DataFrame,
    period: float,
    nharm: int,
    grid_ct: np.ndarray,
    species_levels: List[str],
    nperm: int,
    seed: int,
) -> Tuple[float, float, List[float]]:
    rng = np.random.default_rng(seed)

    # Observed
    X_full, y, _ = _build_design_matrices(
        df, period=period, nharm=nharm, species_specific_curve=True, species_levels=species_levels
    )
    res_obs = _fit_ols(X_full, y)
    curves_obs = _predict_curve(
        res_obs,
        period=period,
        nharm=nharm,
        species_levels=species_levels,
        species_specific_curve=True,
        grid_ct=grid_ct,
    )
    D_obs = _integrated_sq_diff(curves_obs, species_levels)

    animal_to_species = df.groupby("Animal")["Species"].first()
    animals = animal_to_species.index.to_numpy()
    species_by_animal = animal_to_species.values.astype(str)
    nA = int(np.sum(species_by_animal == species_levels[0]))

    D_perm: List[float] = []
    exceed = 0

    for r in range(nperm):
        perm_animals = animals.copy()
        rng.shuffle(perm_animals)

        perm_A = set(perm_animals[:nA])
        perm_species_map = {a: species_levels[0] for a in perm_A}
        for a in perm_animals[nA:]:
            perm_species_map[a] = species_levels[1]

        dfp = df.copy()
        dfp["Species"] = dfp["Animal"].map(perm_species_map).astype(str)

        Xp, yp, _ = _build_design_matrices(
            dfp, period=period, nharm=nharm, species_specific_curve=True, species_levels=species_levels
        )

        try:
            resp = _fit_ols(Xp, yp)
        except Exception:
            continue

        curves_p = _predict_curve(
            resp,
            period=period,
            nharm=nharm,
            species_levels=species_levels,
            species_specific_curve=True,
            grid_ct=grid_ct,
        )
        Dp = _integrated_sq_diff(curves_p, species_levels)
        D_perm.append(Dp)
        if Dp >= D_obs:
            exceed += 1

        if (r + 1) % max(10, nperm // 10) == 0:
            print(f"Permutation {r+1}/{nperm} complete")

    p_perm = (exceed + 1.0) / (len(D_perm) + 1.0)
    return float(D_obs), float(p_perm), D_perm


def _within_animal_ct_shuffle_null2_pvalue(
    df: pd.DataFrame,
    period: float,
    nharm: int,
    grid_ct: np.ndarray,
    nperm: int,
    seed: int,
    species_specific_curve: bool,
    species_levels: Optional[List[str]],
) -> Dict[str, Any]:
    """
    Null 2 Test: Are phase shifts systematically dependent on CT?
    Test stat E = integral f(t)^2 dt (Energy of the PRC).
    Permutation: Shuffle CTs within animal.
    """
    rng = np.random.default_rng(seed)

    # Helper to fit and compute Energy on grid_ct
    # Use trapz for energy integration to match other integrals
    def get_energy(dframe):
        X, y, _ = _build_design_matrices(
            dframe, period=period, nharm=nharm, species_specific_curve=species_specific_curve, species_levels=species_levels
        )
        try:
            res = _fit_ols(X, y)
        except Exception:
            return None

        # Predict on grid for the "first species" (or the only curve)
        # If species_levels is None, we need a dummy call to _predict_curve logic
        # But _predict_curve iterates species_levels.
        # So we manually predict here since we are fitting a single curve (usually).
        # We constructed X_full for dframe. On the grid, we need X_grid.
        
        # Build grid X
        # For single curve, we pretend species is irrelevant.
        # Construct Xg for the grid.
        n_grid = len(grid_ct)
        df_grid = pd.DataFrame({
            "CT": grid_ct,
            "Phase_Shift": np.zeros(n_grid),
            "Species": ["_DUMMY_"] * n_grid, # Ignored if species_levels is None
            "Animal": ["_PRED_"] * n_grid
        })
        Xg, _, _ = _build_design_matrices(
            df_grid, period=period, nharm=nharm, species_specific_curve=species_specific_curve, species_levels=species_levels
        )
        
        # Predicted mean
        fe = np.asarray(res.params)
        mean_curve = Xg @ fe
        
        # Energy = integral (mean_curve^2)
        # Using trapz
        eng = np.trapz(mean_curve**2, grid_ct)
        return float(eng)

    E_perm_empty: List[float] = []
    
    # 1. Observed
    E_obs = get_energy(df)
    if E_obs is None:
        return {
            "E_obs": float("nan"), "p_value": float("nan"), "n_successful": 0,
            "E_perm_mean": None, "E_perm_median": None, "note": "Observed fit failed",
            "E_perm": E_perm_empty
        }

    # 2. Permutation
    # Pre-group indices by animal
    groups = df.groupby("Animal")
    animal_indices = groups.indices # dict: animal_id -> array of row indices

    # We will shuffle CT values in place within copies of df
    ct_values_orig = df["CT"].values.copy()
    
    E_perms = []
    
    for i in range(nperm):
        # Construct permuted CT vector
        ct_perm = ct_values_orig.copy()
        
        # Shuffle within each animal
        # We use the index arrays
        for idxs in animal_indices.values():
            # Extract subsample
            sub_cts = ct_perm[idxs]
            rng.shuffle(sub_cts)
            ct_perm[idxs] = sub_cts
            
        df_perm = df.copy()
        df_perm["CT"] = ct_perm
        
        Ep = get_energy(df_perm)
        if Ep is not None:
            E_perms.append(Ep)

        if (i + 1) % max(10, nperm // 10) == 0:
            print(f"[Null2] Permutation {i+1}/{nperm} complete")

    n_succ = len(E_perms)
    if n_succ == 0:
        return {
            "E_obs": E_obs, "p_value": float("nan"), "n_successful": 0,
            "E_perm_mean": None, "E_perm_median": None, "note": "All perms failed",
            "E_perm": E_perms
        }

    # One-sided p-value: proportion of perms with Energy >= E_obs
    count_exceed = sum(1 for e in E_perms if e >= E_obs)
    p_val = (count_exceed + 1.0) / (n_succ + 1.0)
    
    note = ""
    if n_succ < 0.8 * nperm:
        note = f"Warning: low success rate ({n_succ}/{nperm})"

    return {
        "E_obs": E_obs,
        "p_value": p_val,
        "n_successful": n_succ,
        "E_perm_mean": float(np.mean(E_perms)),
        "E_perm_median": float(np.median(E_perms)),
        "note": note,
        "E_perm": E_perms # Full distribution
    }


def _get_feature_keys(
    delay_window_start: Optional[float], delay_window_end: Optional[float]
) -> Tuple[List[str], List[str], List[str]]:
    """
    Returns (scalar_keys, timing_keys, non_timing_keys).
    scalar_keys includes window metrics only if BOTH window args are provided.
    """
    base_scalar_keys = [
        "max_advance",
        "ct_at_max_advance",
        "max_delay",
        "ct_at_max_delay",
        "peak_to_trough_amplitude",
        "advance_area",
        "delay_area",
        "n_zero_crossings",
        "ct_centroid_delay",
        "centroid_delay_R",
        "ct_centroid_advance",
        "centroid_advance_R",
    ]

    window_keys = []
    if delay_window_start is not None and delay_window_end is not None:
        window_keys = ["delay_area_window", "mean_shift_window", "mean_delay_window"]

    scalar_keys = base_scalar_keys + window_keys

    timing_keys = [
        "ct_at_max_advance",
        "ct_at_max_delay",
        "ct_centroid_delay",
        "ct_centroid_advance",
    ]

    non_timing_keys = [k for k in scalar_keys if k not in timing_keys]
    return scalar_keys, timing_keys, non_timing_keys


def _bootstrap_features(

    df: pd.DataFrame,
    period: float,
    nharm: int,
    grid_ct: np.ndarray,
    species_levels: List[str],
    nboot: int,
    seed: int,
    delay_window_start: Optional[float],
    delay_window_end: Optional[float],
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    animals_by_species = {
        sp: df.loc[df["Species"] == sp, "Animal"].unique().astype(str).tolist()
        for sp in species_levels
    }

    # Observed (point estimate)
    X_full, y, _ = _build_design_matrices(
        df, period=period, nharm=nharm, species_specific_curve=True, species_levels=species_levels
    )
    res_obs = _fit_ols(X_full, y)
    curves_obs = _predict_curve(
        res_obs,
        period=period,
        nharm=nharm,
        species_levels=species_levels,
        species_specific_curve=True,
        grid_ct=grid_ct,
    )
    feats_obs = {
        sp: _extract_features_from_curve(
            curves_obs[sp]["ct"],
            curves_obs[sp]["mean"],
            period,
            delay_window_start=delay_window_start,
            delay_window_end=delay_window_end,
        )
        for sp in species_levels
    }

    scalar_keys, timing_keys, non_timing_keys = _get_feature_keys(delay_window_start, delay_window_end)

    boot = {sp: {k: [] for k in scalar_keys} for sp in species_levels}

    A = species_levels[0]
    B = species_levels[1]

    for b in range(nboot):
        parts = []
        for sp in species_levels:
            pool = animals_by_species[sp]
            sampled = rng.choice(pool, size=len(pool), replace=True).tolist()
            for dup_idx, an in enumerate(sampled):
                sub = df[(df["Species"] == sp) & (df["Animal"] == an)].copy()
                sub["Animal"] = sub["Animal"] + f"__BOOT{b}__DUP{dup_idx}"
                parts.append(sub)

        dfb = pd.concat(parts, ignore_index=True)
        dfb["CT"] = np.mod(dfb["CT"].values, period)

        try:
            Xb, yb, _ = _build_design_matrices(
                dfb, period=period, nharm=nharm, species_specific_curve=True, species_levels=species_levels
            )
            resb = _fit_ols(Xb, yb)
        except Exception:
            continue

        curves_b = _predict_curve(
            resb,
            period=period,
            nharm=nharm,
            species_levels=species_levels,
            species_specific_curve=True,
            grid_ct=grid_ct,
        )
        feats_b = {
            sp: _extract_features_from_curve(
                curves_b[sp]["ct"],
                curves_b[sp]["mean"],
                period,
                delay_window_start=delay_window_start,
                delay_window_end=delay_window_end,
            )
            for sp in species_levels
        }

        for sp in species_levels:
            for k in scalar_keys:
                boot[sp][k].append(float(feats_b[sp][k]))

        if (b + 1) % max(10, nboot // 10) == 0:
            print(f"Bootstrap {b+1}/{nboot} complete")

    boot_diff: Dict[str, Any] = {}

    # Non-timing diffs are linear
    for k in non_timing_keys:
        diffs = (np.asarray(boot[B][k], dtype=float) - np.asarray(boot[A][k], dtype=float)).tolist()
        boot_diff[k] = _linear_ci(diffs)

    # Timing diffs are wrapped
    for k in timing_keys:
        diffs_wrapped = _wrap_diff_hours(
            np.asarray(boot[B][k], dtype=float) - np.asarray(boot[A][k], dtype=float),
            period=period,
        ).tolist()
        boot_diff[f"{k}_wrapped_diff_hours"] = _linear_ci(diffs_wrapped)

    boot_summary = {
        "observed_features": feats_obs,
        "bootstrap_species": {
            sp: {
                **{k: _linear_ci(boot[sp][k]) for k in non_timing_keys},
                **{k: _circular_summary(boot[sp][k], period=period) for k in timing_keys},
            }
            for sp in species_levels
        },
        "bootstrap_diff_B_minus_A": boot_diff,
        "scalar_keys": scalar_keys,
        "timing_keys": timing_keys,
        "non_timing_keys": non_timing_keys,
        "delay_window": (
            None
            if delay_window_start is None or delay_window_end is None
            else {
                "start": float(np.mod(delay_window_start, period)),
                "end": float(np.mod(delay_window_end, period)),
            }
        ),
        "timing_note": (
            "Timing keys are summarized on the circle (circ_mean and shortest-arc 95% interval). "
            "Between-species timing differences are wrapped into (-period/2, period/2] hours and summarized linearly."
        ),
        "centroid_note": (
            "ct_centroid_delay and ct_centroid_advance are circular weighted means of CT using weights "
            "w_del(t)=max(-f(t),0) and w_adv(t)=max(f(t),0). centroid_delay_R and centroid_advance_R are resultant "
            "lengths (0 diffuse or multi-lobed, 1 tight single lobe)."
        ),
    }
    return boot_summary


def _animal_blocked_permutation_feature_pvalues(
    df: pd.DataFrame,
    period: float,
    nharm: int,
    grid_ct: np.ndarray,
    species_levels: List[str],
    nperm: int,
    seed: int,
    delay_window_start: Optional[float],
    delay_window_end: Optional[float],
    scalar_keys: List[str],
    timing_keys: List[str],
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Observed (point estimate), strictly local computation
    X_full, y, _ = _build_design_matrices(
        df, period=period, nharm=nharm, species_specific_curve=True, species_levels=species_levels
    )
    res_obs = _fit_ols(X_full, y)
    curves_obs = _predict_curve(
        res_obs,
        period=period,
        nharm=nharm,
        species_levels=species_levels,
        species_specific_curve=True,
        grid_ct=grid_ct,
    )
    feats_obs = {
        sp: _extract_features_from_curve(
            curves_obs[sp]["ct"],
            curves_obs[sp]["mean"],
            period,
            delay_window_start=delay_window_start,
            delay_window_end=delay_window_end,
        )
        for sp in species_levels
    }

    A = species_levels[0]
    B = species_levels[1]

    obs_diffs: Dict[str, float] = {}
    for k in scalar_keys:
        val_a = float(feats_obs[A][k])
        val_b = float(feats_obs[B][k])
        raw_diff = val_b - val_a
        if k in timing_keys:
            obs_diffs[f"{k}_wrapped_diff_hours"] = float(_wrap_diff_hours(raw_diff, period))
        else:
            obs_diffs[k] = raw_diff

    # Setup perms
    animal_to_species = df.groupby("Animal")["Species"].first()
    animals = animal_to_species.index.to_numpy()
    species_by_animal = animal_to_species.values.astype(str)
    nA = int(np.sum(species_by_animal == species_levels[0]))

    diff_keys = list(obs_diffs.keys())
    perm_diff_dist: Dict[str, List[float]] = {k: [] for k in diff_keys}

    successful_perms = 0
    for r in range(nperm):
        perm_animals = animals.copy()
        rng.shuffle(perm_animals)

        perm_A = set(perm_animals[:nA])
        perm_species_map = {a: species_levels[0] for a in perm_A}
        for a in perm_animals[nA:]:
            perm_species_map[a] = species_levels[1]

        dfp = df.copy()
        dfp["Species"] = dfp["Animal"].map(perm_species_map).astype(str)

        Xp, yp, _ = _build_design_matrices(
            dfp, period=period, nharm=nharm, species_specific_curve=True, species_levels=species_levels
        )

        try:
            resp = _fit_ols(Xp, yp)
        except Exception:
            continue

        curves_p = _predict_curve(
            resp,
            period=period,
            nharm=nharm,
            species_levels=species_levels,
            species_specific_curve=True,
            grid_ct=grid_ct,
        )
        feats_p = {
            sp: _extract_features_from_curve(
                curves_p[sp]["ct"],
                curves_p[sp]["mean"],
                period,
                delay_window_start=delay_window_start,
                delay_window_end=delay_window_end,
            )
            for sp in species_levels
        }

        # Calculate diffs
        for k in scalar_keys:
            val_a_p = float(feats_p[A][k])
            val_b_p = float(feats_p[B][k])
            raw_diff_p = val_b_p - val_a_p
            
            target_key = f"{k}_wrapped_diff_hours" if k in timing_keys else k
            
            if k in timing_keys:
                perm_diff_dist[target_key].append(float(_wrap_diff_hours(raw_diff_p, period)))
            else:
                perm_diff_dist[target_key].append(raw_diff_p)

        successful_perms += 1
        if (r + 1) % max(10, nperm // 10) == 0:
            print(f"Feature Permutation {r+1}/{nperm} complete")

    # Compute p-values (two-sided)
    p_values: Dict[str, float] = {}
    for k in diff_keys:
        obs_val = obs_diffs[k]
        dist = np.array(perm_diff_dist[k])
        # Two-sided p-value: proportion of null distribution with absolute value >= observed absolute value
        if len(dist) > 0:
            count = np.sum(np.abs(dist) >= np.abs(obs_val))
            p_val = (count + 1.0) / (len(dist) + 1.0)
            p_values[k] = float(p_val)
        else:
            p_values[k] = float("nan")

    note = "Two-sided p-value: (count(|null| >= |obs|) + 1) / (n_successful + 1). Timing diffs wrapped to (-period/2, period/2]."
    if successful_perms < 0.8 * nperm:
        note += f" WARNING: Low successful permutation count ({successful_perms}/{nperm})."

    return {
        "observed_diffs": obs_diffs,
        "p_values": p_values,
        "n_successful": successful_perms,
        "note": note,
    }, perm_diff_dist


def _plot_curves(curves: Dict[str, Dict[str, np.ndarray]], outpath: str, title: str) -> None:
    plt.figure(figsize=(8, 5))
    for sp, d in curves.items():
        plt.plot(d["ct"], d["mean"], label=f"{sp} mean")
        plt.fill_between(d["ct"], d["ci_low"], d["ci_high"], alpha=0.2, label=f"{sp} 95% CI")
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("CT (hours)")
    plt.ylabel("Phase shift")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def _plot_difference(
    res_full,
    period: float,
    nharm: int,
    species_levels: List[str],
    grid_ct: np.ndarray,
    outpath: str,
) -> None:
    """
    Plots the difference curve (B - A) with statsmodels Delta Method 95% CI.
    CI is for the mean difference (fixed effects), not permutation-based.
    """
    a, b = species_levels[0], species_levels[1]
    
    # We need to construct the contrast dX = X_B - X_A on the grid
    # A
    df_pred_a = pd.DataFrame(
        {
            "Species": [a] * len(grid_ct),
            "Animal": ["_PRED_"] * len(grid_ct),
            "CT": grid_ct,
            "Phase_Shift": np.zeros_like(grid_ct, dtype=float),
        }
    )
    X_a, _, _ = _build_design_matrices(
        df_pred_a,
        period=period,
        nharm=nharm,
        species_specific_curve=True,
        species_levels=species_levels,
    )
    
    # B
    df_pred_b = pd.DataFrame(
        {
            "Species": [b] * len(grid_ct),
            "Animal": ["_PRED_"] * len(grid_ct),
            "CT": grid_ct,
            "Phase_Shift": np.zeros_like(grid_ct, dtype=float),
        }
    )
    X_b, _, _ = _build_design_matrices(
        df_pred_b,
        period=period,
        nharm=nharm,
        species_specific_curve=True,
        species_levels=species_levels,
    )

    dX = X_b - X_a

    params = np.asarray(res_full.params)
    cov = np.asarray(res_full.cov_params())

    diff_mean = dX @ params
    # Pointwise variance of the contrast: dX_i @ Cov @ dX_i.T
    diff_var = np.einsum("ij,jk,ik->i", dX, cov, dX)
    diff_var = np.maximum(diff_var, 0.0)
    diff_se = np.sqrt(diff_var)

    ci_low = diff_mean - 1.96 * diff_se
    ci_high = diff_mean + 1.96 * diff_se

    plt.figure(figsize=(8, 5))
    plt.plot(grid_ct, diff_mean, label=f"{b} - {a}")
    plt.fill_between(grid_ct, ci_low, ci_high, alpha=0.2, label="Delta-method 95% CI")
    plt.axhline(0.0, linewidth=1)
    plt.xlabel("CT (hours)")
    plt.ylabel("Difference in phase shift")
    plt.title("PRC difference curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV/TSV with columns: Species, Animal, CT, Phase_Shift")
    ap.add_argument("--sep", default=None, help="Delimiter (default inferred by extension)")
    ap.add_argument("--period", type=float, default=24.0, help="Circadian period (default 24.0)")
    ap.add_argument("--nharm", type=int, default=3, help="Number of harmonics for Fourier regression (default 3)")
    ap.add_argument("--grid_n", type=int, default=2001, help="Number of points in CT grid for integration (default 2001)")
    ap.add_argument("--nperm", type=int, default=2000, help="Number of permutations (default 2000)")
    ap.add_argument("--nboot", type=int, default=0, help="Number of bootstraps (default 0, off)")
    ap.add_argument("--seed", type=int, default=123, help="Random seed (default 123)")
    ap.add_argument("--outdir", default="prc_compare_out", help="Output directory")
    ap.add_argument(
        "--delay_window_start", type=float, default=None, help="Start of delay window (CT hours) for windowed metrics"
    )
    ap.add_argument(
        "--delay_window_end", type=float, default=None, help="End of delay window (CT hours)"
    )
    ap.add_argument("--feature_perm", action="store_true", help="Run animal-blocked feature permutation tests (default False)")

    # Null 2 (CT-independence)
    ap.add_argument("--null2_test", action="store_true", help="Run Null 2 test for CT-independence (within-animal shuffle)")
    ap.add_argument("--null2_nperm", type=int, default=None, help="Permutations for Null 2 (defaults to --nperm)")

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Defaults
    if args.null2_nperm is None:
        args.null2_nperm = args.nperm

    # Early validation
    if (args.delay_window_start is None) != (args.delay_window_end is None):
        _die("Must provide BOTH --delay_window_start and --delay_window_end or NEITHER.")

    _ensure_outdir(args.outdir)

    print(f"Loading {args.input}...")
    if args.sep is None:
        sep = "\t" if (args.input.lower().endswith(".tsv") or args.input.lower().endswith(".txt")) else ","
    else:
        sep = args.sep

    df = pd.read_csv(args.input, sep=sep)
    df = _validate_and_clean(df, period=args.period)
    species_levels = sorted(df["Species"].unique().tolist())
    print(f"Species levels: {species_levels}")
    print(f"Animals per species:\n{df.groupby('Species')['Animal'].nunique()}")
    print(f"Stimulations per species:\n{df.groupby('Species').size()}")

    # Generate grid
    grid_ct = np.linspace(0, args.period, args.grid_n, endpoint=False)

    # Null 2 Test (Early execution to allow < 2 species)
    null2_summary = None
    if args.null2_test:
        print(f"\nRunning Null 2 (CT-independence) tests (nperm={args.null2_nperm})...")
        null2_summary = {}
        
        # 1. Full Dataset
        print("  [Null2] Full dataset...")
        res_full_n2 = _within_animal_ct_shuffle_null2_pvalue(
            df=df,
            period=args.period,
            nharm=args.nharm,
            grid_ct=grid_ct,
            nperm=args.null2_nperm,
            seed=args.seed + 2000,
            species_specific_curve=False, # Single common curve
            species_levels=None           # Ignore species differences
        )
        # Extract distribution safely
        E_perm_full = res_full_n2.pop("E_perm", [])
        
        # Ensure header even if empty
        full_perm_csv = "null2_full_E_perm.csv"
        if not E_perm_full:
            pd.DataFrame(columns=["E_perm"]).to_csv(os.path.join(args.outdir, full_perm_csv), index=False)
        else:
            pd.DataFrame({"E_perm": E_perm_full}).to_csv(os.path.join(args.outdir, full_perm_csv), index=False)
        
        res_full_n2["perm_csv_path"] = full_perm_csv
        
        with open(os.path.join(args.outdir, "null2_full.json"), "w", encoding="utf-8") as f:
            json.dump(res_full_n2, f, indent=2)
            
        null2_summary["full"] = res_full_n2
        
        # 2. Per-Species (if >= 1 species present)
        if len(species_levels) >= 1:
            null2_summary["per_species"] = {}
            for sp in species_levels:
                print(f"  [Null2] Species {sp}...")
                df_sp = df[df["Species"] == sp].copy()
                res_sp_n2 = _within_animal_ct_shuffle_null2_pvalue(
                    df=df_sp,
                    period=args.period,
                    nharm=args.nharm,
                    grid_ct=grid_ct,
                    nperm=args.null2_nperm,
                    seed=args.seed + 3000 + species_levels.index(sp),
                    species_specific_curve=False,
                    species_levels=None
                )
                E_perm_sp = res_sp_n2.pop("E_perm", [])
                
                safe_sp = sp.replace(" ", "_").replace("/", "_")
                sp_perm_csv = f"null2_{safe_sp}_E_perm.csv"
                
                if not E_perm_sp:
                    pd.DataFrame(columns=["E_perm"]).to_csv(os.path.join(args.outdir, sp_perm_csv), index=False)
                else:
                    pd.DataFrame({"E_perm": E_perm_sp}).to_csv(os.path.join(args.outdir, sp_perm_csv), index=False)

                res_sp_n2["perm_csv_path"] = sp_perm_csv

                with open(os.path.join(args.outdir, f"null2_{safe_sp}.json"), "w", encoding="utf-8") as f:
                    json.dump(res_sp_n2, f, indent=2)
                
                null2_summary["per_species"][sp] = res_sp_n2

    # Enforce exactly 2 species for the main comparison
    if len(species_levels) != 2:
        if args.null2_test:
            # Early exit for Null 2 run
            print(f"Null2 completed. Skipping main PRC comparison because species_levels != 2 (found {len(species_levels)}).")
            summary = {
                "run_metadata": {
                    "input": args.input,
                    "outdir": args.outdir,
                    "period": args.period,
                    "nharm": args.nharm,
                    "grid_n": args.grid_n,
                    "seed": args.seed,
                    "nperm": args.nperm,
                    "null2_nperm": args.null2_nperm,
                    "species_levels": species_levels,
                    "n_animals_by_species": df.groupby("Species")["Animal"].nunique().to_dict(),
                    "n_stimulations_by_species": df.groupby("Species").size().to_dict(),
                },
                "null2_ct_independence": null2_summary,
                "note": "Null2-only run. Main PRC comparison requires exactly 2 species and was skipped."
            }
            with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            sys.exit(0)
        else:
            _die(f"This script currently requires exactly 2 species levels for PRC comparison. Found: {len(species_levels)}.")

    # 1) Fit full model on observed data
    print("Fitting species-specific PRC model (OLS Fourier)...")
    names_full = []
    try:
        X_full, y_full, names_full = _build_design_matrices(
            df,
            period=args.period,
            nharm=args.nharm,
            species_specific_curve=True,
            species_levels=species_levels,
        )
        res_full = _fit_ols(X_full, y_full)
    except Exception as e:
        _die(f"OLS fit failed: {e}")

    # Predict curves
    curves_full = _predict_curve(
        res_full,
        period=args.period,
        nharm=args.nharm,
        species_levels=species_levels,
        species_specific_curve=True,
        grid_ct=grid_ct,
    )

    # Extract point estimate features
    features = {
        sp: _extract_features_from_curve(
            curves_full[sp]["ct"],
            curves_full[sp]["mean"],
            args.period,
            delay_window_start=args.delay_window_start,
            delay_window_end=args.delay_window_end,
        )
        for sp in species_levels
    }

    # 2) Permutation test for distance D
    print(
        f"Running animal-blocked permutation test for distance D ({args.nperm} perms)..."
    )
    D_obs, p_perm, D_perm = _animal_blocked_permutation_pvalue(
        df=df,
        period=args.period,
        nharm=args.nharm,
        grid_ct=grid_ct,
        species_levels=species_levels,
        nperm=args.nperm,
        seed=args.seed,
    )
    print(f"  D_obs = {D_obs:.5f}")
    print(f"  p_value = {p_perm:.5f}")

    # 3) Bootstrap features
    boot_summary = None
    if args.nboot > 0:
        print(f"Running bootstrap feature extraction ({args.nboot} boots)...")
        boot_summary = _bootstrap_features(
            df=df,
            period=args.period,
            nharm=args.nharm,
            grid_ct=grid_ct,
            species_levels=species_levels,
            nboot=args.nboot,
            seed=args.seed + 999,
            delay_window_start=args.delay_window_start,
            delay_window_end=args.delay_window_end,
        )
        with open(os.path.join(args.outdir, "prc_features_bootstrap.json"), "w", encoding="utf-8") as f:
            json.dump(boot_summary, f, indent=2)

        # Print bootstrap summaries
        scalar_keys, timing_keys, _ = _get_feature_keys(args.delay_window_start, args.delay_window_end)

        print("\nBootstrap 95% CI Summary:")
        for sp in species_levels:
            print(f"--- Species: {sp} ---")
            for k in scalar_keys:
                if k in timing_keys:
                    # Circular summary
                    d = boot_summary["bootstrap_species"][sp].get(k, {})
                    mu = d.get("circ_mean", float("nan"))
                    width = d.get("arc_width", float("nan"))
                    print(f"  {k}: mean={mu:.4f}, 95% arc width={width:.4f} (hours)")
                else:
                    # Linear summary
                    d = boot_summary["bootstrap_species"][sp].get(k, {})
                    mu = d.get("mean", float("nan"))
                    lo = d.get("ci2p5", float("nan"))
                    hi = d.get("ci97p5", float("nan"))
                    print(f"  {k}: mean={mu:.4f}, 95% CI=[{lo:.4f}, {hi:.4f}]")

    with open(os.path.join(args.outdir, "prc_features.json"), "w", encoding="utf-8") as f:
        json.dump(features, f, indent=2)

    # Feature Permutation Test (Optional)
    perm_feat_summary = None
    if args.feature_perm:
        print(f"\nRunning animal-blocked feature permutation tests (nperm={args.nperm})...")
        
        feature_scalar_keys, feature_timing_keys, _ = _get_feature_keys(
            args.delay_window_start, args.delay_window_end
        )

        perm_feat, perm_feat_dist = _animal_blocked_permutation_feature_pvalues(
            df=df,
            period=args.period,
            nharm=args.nharm,
            grid_ct=grid_ct,
            species_levels=species_levels,
            nperm=args.nperm,
            seed=args.seed + 1000,
            delay_window_start=args.delay_window_start,
            delay_window_end=args.delay_window_end,
            scalar_keys=feature_scalar_keys,
            timing_keys=feature_timing_keys,
        )

        with open(os.path.join(args.outdir, "feature_perm_pvalues.json"), "w", encoding="utf-8") as f:
            json.dump(perm_feat, f, indent=2)

        # Save permutation null dists (long format)
        perm_rows = []
        for k, dist in perm_feat_dist.items():
            for i, val in enumerate(dist):
                perm_rows.append({"feature_key": k, "perm_index": i, "diff_value": val})
        if perm_rows:
            pd.DataFrame(perm_rows).to_csv(os.path.join(args.outdir, "feature_perm_null_diffs.csv"), index=False)
        
        perm_feat_summary = {
            "p_values": perm_feat["p_values"],
            "n_successful": perm_feat["n_successful"],
            "note": perm_feat["note"],
        }
    else:
        print("Skipping feature permutation tests (use --feature_perm to enable)")

    # Save permutation distribution for D
    if len(D_perm) > 0:
        pd.DataFrame({"D_perm": D_perm}).to_csv(os.path.join(args.outdir, "D_perm.csv"), index=False)

    # Plots
    _plot_curves(curves_full, os.path.join(args.outdir, "prc_fits.png"), title="Species-specific PRC fits (OLS Fourier)")
    _plot_difference(
        res_full,
        period=args.period,
        nharm=args.nharm,
        species_levels=species_levels,
        grid_ct=grid_ct,
        outpath=os.path.join(args.outdir, "prc_difference.png"),
    )

    # Write fitted curves
    curve_rows = []
    for sp in species_levels:
        d = curves_full[sp]
        for ct, mean, lo, hi in zip(d["ct"], d["mean"], d["ci_low"], d["ci_high"]):
            curve_rows.append(
                {"Species": sp, "CT": float(ct), "Mean": float(mean), "CI_Low": float(lo), "CI_High": float(hi)}
            )
    pd.DataFrame(curve_rows).to_csv(os.path.join(args.outdir, "fitted_curves.csv"), index=False)

    # Write feature tables (point estimates)
    feat_rows = []
    for sp in species_levels:
        f = features[sp]
        row = {
            "Species": sp,
            "max_advance": f["max_advance"],
            "ct_at_max_advance": f["ct_at_max_advance"],
            "max_delay": f["max_delay"],
            "ct_at_max_delay": f["ct_at_max_delay"],
            "ct_centroid_delay": f.get("ct_centroid_delay", np.nan),
            "centroid_delay_R": f.get("centroid_delay_R", np.nan),
            "ct_centroid_advance": f.get("ct_centroid_advance", np.nan),
            "centroid_advance_R": f.get("centroid_advance_R", np.nan),
            "peak_to_trough_amplitude": f["peak_to_trough_amplitude"],
            "advance_area": f["advance_area"],
            "delay_area": f["delay_area"],
            "n_zero_crossings": f["n_zero_crossings"],
            "zero_crossings_ct": ";".join([f"{z:.6g}" for z in f["zero_crossings_ct"]]),
        }
        if args.delay_window_start is not None and args.delay_window_end is not None:
            row["delay_window_start"] = f.get("delay_window_start", np.nan)
            row["delay_window_end"] = f.get("delay_window_end", np.nan)
            row["delay_window_len"] = f.get("delay_window_len", np.nan)
            row["delay_area_window"] = f.get("delay_area_window", np.nan)
            row["mean_shift_window"] = f.get("mean_shift_window", np.nan)
            row["mean_delay_window"] = f.get("mean_delay_window", np.nan)

        feat_rows.append(row)

    pd.DataFrame(feat_rows).to_csv(os.path.join(args.outdir, "prc_features.csv"), index=False)

    # Summary JSON update
    summary = {
        "input": args.input,
        "period": args.period,
        "nharm": args.nharm,
        "grid_n": args.grid_n,
        "nperm": args.nperm,
        "nboot": args.nboot,
        "seed": args.seed,
        "species_levels": species_levels,
        "n_animals_by_species": df.groupby("Species")["Animal"].nunique().to_dict(),
        "n_stimulations_by_species": df.groupby("Species").size().to_dict(),
        "delay_window": (
            None
            if args.delay_window_start is None or args.delay_window_end is None
            else {
                "start": float(np.mod(args.delay_window_start, args.period)),
                "end": float(np.mod(args.delay_window_end, args.period)),
            }
        ),
        "distance_D_obs": float(D_obs),
        "permutation": {
            "p_value": float(p_perm),
            "n_successful_perms": int(len(D_perm)),
            "D_perm_mean": float(np.mean(D_perm)) if len(D_perm) else None,
            "D_perm_median": float(np.median(D_perm)) if len(D_perm) else None,
        },
        "feature_permutation": perm_feat_summary,
        "ols_params_full": dict(zip(names_full, res_full.params.tolist())),
        "features_point_estimates": features,
        "bootstrap_features": boot_summary,
        "null2_ct_independence": null2_summary,
    }

    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
