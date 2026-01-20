# PRC Comparison Analysis

## Overview
This script (`compare_prc_ols_features.py`) fits species-specific Phase Response Curves (PRCs) using Periodic (Fourier) OLS regression. It compares the PRCs globally using an animal-blocked permutation test to rigorously account for repeated measures (multiple stimulations per animal). It extracts biologically interpretable features (advances, delays, centroids, areas) and can optionally compute confidence intervals for these features using animal-level bootstrapping.

The statistical unit for all permutation and bootstrap tests is the **ANIMAL**, ensuring that repeated stimulations within an animal are treated as dependent observations.

## Inputs
The script requires a CSV or TSV file with the following columns:

- **Species**: The group label (e.g., "Mmus", "Rattus"). The script requires exactly two species levels.
- **Animal**: Unique identifier for each animal.
- **CT**: Circadian Time of the stimulation, in circadian hours (typically 0 to 24, e.g., 0 to <23.8). The script wraps values into [0, period).
- **Phase_Shift**: The observed phase shift in hours (or the same units as the period).

## Outputs
The script generates the following files in the specified `--outdir`:

| Filename | Description | Condition |
| :--- | :--- | :--- |
| `summary.json` | Master JSON with model params, p-values, feature point estimates, and bootstrap summaries. | Always |
| `prc_fits.png` | Plot of observed data points and fitted global/species curves with 95% CI bands. | Always |
| `prc_difference.png` | Plot of the difference curve (B - A) with 95% CI band (delta method). | Always |
| `fitted_curves.csv` | The fitted mean curve and 95% CIs evaluated on the fine grid. | Always |
| `prc_features.csv` | Table of point estimates for all extracted features for each species. | Always |
| `prc_features.json` | JSON version of the point estimates. | Always |
| `D_perm.csv` | The null distribution of the distance metric D from the permutation test. | Always |
| `prc_features_bootstrap.json` | Animal-level bootstrap distributions and 95% CIs for all features. | Only if `--nboot > 0` |
| `feature_perm_pvalues.json` | P-values and summary stats for animal-blocked feature permutation tests. | Only if `--feature_perm` |
| `feature_perm_null_diffs.csv`| Full null distributions of feature differences (B - A) from permutation. | Only if `--feature_perm` |

## Statistical Tests & Interpretation

### 1. Global PRC Difference (Animal-Blocked Permutation Test)
- **Metric**: Integrated Squared Difference ($D$) between the two species' fitted curves ($f_A(t)$ and $f_B(t)$):
  $D = \int (f_B(t) - f_A(t))^2 dt$
- **Procedure**: Animals (all their data rows) are permuted between species labels (animal-blocked shuffling). The model is refit to each permuted dataset to build a null distribution of $D$.
- **P-value**: Two-sided p-value calculated as:
  $p = (\text{count}(D_{\text{perm}} \ge D_{\text{obs}}) + 1) / (N_{\text{perm}} + 1)$
- **Interpretation**: A significant p-value indicates the PRCs are different in overall shape or magnitude.

### 2. Feature Permutation Test (Optional)
- **Metric**: Difference in specific features (e.g., max_advance_B - max_advance_A).
- **Procedure**: Uses the same animal-blocked permutations.
- **P-value**: Two-sided p-value:
  $p = (\text{count}(|\Delta_{\text{null}}| \ge |\Delta_{\text{obs}}|) + 1) / (N_{\text{perm}} + 1)$
- **Timing Features**: Differences in timing features are wrapped to $(-period/2, period/2]$ hours to handle circular boundaries correctly.

### 3. Bootstrap Confidence Intervals (Optional)
- **Procedure**: Resamples animals with replacement *within* each species (preserving N animals per group). The model is refit to each bootstrap sample.
- **Timing CIs**: Confidence intervals for circular timing features (like centroids) are computed using the "shortest arc" method to correctly handle the circular wrap-around at 24h.

## Feature Definitions (from the fitted PRC f(CT))

### Peak and Timing (Circadian Hours)
- **max_advance**: Largest positive phase shift on the fitted curve.
- **ct_at_max_advance**: CT where the max advance occurs.
- **max_delay**: Most negative phase shift (largest delay).
- **ct_at_max_delay**: CT where the max delay occurs.
- **peak_to_trough_amplitude**: Vertical range of the curve ($max - min$).

### Areas (Phase-shift units * Hours)
- **advance_area**: Total integrated area of the positive (advance) portion of the curve.
- **delay_area**: Total integrated area of the negative (delay) portion of the curve.

### Zero Crossings
- **zero_crossings_ct**: CT values where the curve crosses zero.
- **n_zero_crossings**: Count of zero crossings.

### Centroids (Circular Center of Mass)
- **ct_centroid_advance**: Weighted circular mean CT of the advance lobe.
- **centroid_advance_R**: Concentration of the advance lobe (0=diffuse, 1=point).
- **ct_centroid_delay**: Weighted circular mean CT of the delay lobe.
- **centroid_delay_R**: Concentration of the delay lobe.

### Window Metrics (Optional)
Computed only if a delay window is defined (e.g., CT 10-14).
- **delay_area_window**: Integrated negative area specifically within the window.
- **mean_shift_window**: Average signed phase shift within the window.
- **mean_delay_window**: Average delay magnitude (negatives only) within the window.

## How to run

### 1. Minimal Run
Runs the global D permutation test and outputs point estimates.

    python compare_prc_ols_features.py \
        --input "data/combined_data.csv" \
        --outdir "results/simple_run" \
        --nperm 2000

### 2. With Bootstrap CIs
Adds animal-level bootstrapping (e.g., 2000 iterations) to get confidence intervals.

    python compare_prc_ols_features.py \
        --input "data/combined_data.csv" \
        --outdir "results/boot_run" \
        --nboot 2000

### 3. With Window Metrics
Computes metrics specifically for a "dead zone" or window of interest (e.g., CT 11.5 to 14.5). Both parameters are required.

    python compare_prc_ols_features.py \
        --input "data/combined_data.csv" \
        --outdir "results/window_run" \
        --delay_window_start 11.5 \
        --delay_window_end 14.5

### 4. With Feature Permutation
Enables the specific permutation tests for every feature (max_advance, centroids, etc.).

    python compare_prc_ols_features.py \
        --input "data/combined_data.csv" \
        --outdir "results/full_test" \
        --feature_perm \
        --nperm 5000

## Notes on Parameters
- **--nharm**: Number of Fourier harmonics. Default is 3. Lower values (e.g., 2) produce smoother curves; higher values capture more complex shapes but may overfit.
- **--grid_n**: Resolution of the CT grid for integration. Default 2001 is usually sufficient.
- **--nperm**: Number of permutations. Resolves p-values down to $\approx 1/N$. Use at least 1000-2000 for publication.

## Reproducibility
- **--seed**: Sets the random seed for both permutation and bootstrap resampling. Results are deterministic for a fixed seed, but will vary slightly with different seeds due to Monte Carlo sampling variance.

## Common Failure Modes
- **Missing Columns**: Ensure headers exactly match `Species`, `Animal`, `CT`, `Phase_Shift`.
- **Species Levels**: The script currently supports exactly **2** species for comparison. Filtering your CSV to just two groups is required.
- **Window Arguments**: You must provide **BOTH** `--delay_window_start` and `--delay_window_end` or neither. Providing just one will cause an error.
