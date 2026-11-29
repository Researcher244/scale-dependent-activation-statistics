#!/usr/bin/env python3
"""Reproduce the joint-bootstrap columns of Table 9 from repository data.

Run from the repository root or from any working directory:
    python analysis/reproduce_table9_bootstrap.py

By default the script first regenerates analysis/generated/run_outcomes.csv and
analysis/generated/permutation_ten_settings.csv using the repository's two
existing analysis scripts, then computes all ten Table 9 rows.  It performs no
neural-network training and no descriptor/scale selection.

The bootstrap follows Section 4.5: sample activation rows with replacement,
then sample five seed labels with replacement and apply the same sampled seed
list to every sampled activation.  Mean test accuracy is rounded to 12 decimal
places; descriptors are rounded to 9 decimal places; average ranks are used
for ties; undefined replicates are omitted from percentile intervals.

A single fixed RNG seed is reset for each setting.  This makes every setting
independently reproducible and allows the Fashion-MNIST no-BN bootstrap to be
checked against the already-deposited reference JSON.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
GENERATED = ANALYSIS / "generated"

# Table 9 order and labels from the manuscript.
SETTINGS = [
    ("mnist_bn10", "MNIST BN10"),
    ("mnist_bn35", "MNIST BN35"),
    ("cifar10_bn30", "CIFAR BN30"),
    ("cifar10_bn40", "CIFAR BN40"),
    ("fashionmnist_bn35", "Fashion BN35"),
    ("mnist_nonorm10", "MNIST no-BN10"),
    ("mnist_nonorm15", "MNIST no-BN15"),
    ("cifar10_nonorm15", "CIFAR no-BN15"),
    ("cifar10_resnet32", "CIFAR ResNet32"),
    ("fashionmnist_nonorm10", "Fashion no-BN10"),
]

# Historical values transcribed from the submitted manuscript's Table 9.
# These are comparison columns only; regenerated values below are computed
# from the deposited run outcomes and the selected seed.
PUBLISHED = {
    "mnist_bn10": {"tau_b": .766, "ra_lo": .776, "ra_hi": .969, "delta_lo": .044, "delta_hi": .938},
    "mnist_bn35": {"tau_b": .757, "ra_lo": .749, "ra_hi": .964, "delta_lo": .037, "delta_hi": .778},
    "cifar10_bn30": {"tau_b": .677, "ra_lo": .564, "ra_hi": .936, "delta_lo": .090, "delta_hi": 1.004},
    "cifar10_bn40": {"tau_b": .509, "ra_lo": .319, "ra_hi": .860, "delta_lo": .043, "delta_hi": .873},
    "fashionmnist_bn35": {"tau_b": .801, "ra_lo": .765, "ra_hi": .977, "delta_lo": .006, "delta_hi": .748},
    "mnist_nonorm10": {"tau_b": .648, "ra_lo": .522, "ra_hi": .939, "delta_lo": -.351, "delta_hi": .501},
    "mnist_nonorm15": {"tau_b": .517, "ra_lo": .330, "ra_hi": .890, "delta_lo": -.559, "delta_hi": .030},
    "cifar10_nonorm15": {"tau_b": .373, "ra_lo": -.061, "ra_hi": .849, "delta_lo": -.929, "delta_hi": -.057},
    "cifar10_resnet32": {"tau_b": .293, "ra_lo": -.023, "ra_hi": .739, "delta_lo": -.028, "delta_hi": .943},
    "fashionmnist_nonorm10": {"tau_b": .553, "ra_lo": .421, "ra_hi": .890, "delta_lo": -.455, "delta_hi": .226},
}


def run_script(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required repository script not found: {path}")
    subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlations with average ranks for ties."""
    xr = rankdata(x, axis=1, method="average")
    yr = rankdata(y, axis=1, method="average")
    xr = xr - xr.mean(axis=1, keepdims=True)
    yr = yr - yr.mean(axis=1, keepdims=True)
    numerator = np.sum(xr * yr, axis=1)
    denominator = np.sqrt(np.sum(xr * xr, axis=1) * np.sum(yr * yr, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return numerator / denominator


def bootstrap_setting(
    outcomes: pd.DataFrame,
    descriptors: pd.DataFrame,
    constructed: list[str],
    experiment: str,
    label: str,
    draws: int,
    seed: int,
) -> dict[str, object]:
    frame = outcomes.loc[outcomes["experiment"].eq(experiment)].copy()
    if frame.empty:
        raise ValueError(f"No run outcomes found for {experiment}.")

    # Pivot to one row per constructed activation and one column per seed.
    frame = frame.loc[frame["activation"].isin(constructed)]
    if frame.duplicated(["activation", "seed"]).any():
        dupes = frame.loc[frame.duplicated(["activation", "seed"], keep=False), ["activation", "seed"]]
        raise ValueError(f"Duplicate activation/seed outcomes in {experiment}:\n{dupes}")
    y_frame = frame.pivot(index="activation", columns="seed", values="test_acc")
    y_frame = y_frame.reindex(constructed)
    y_frame = y_frame.reindex(columns=sorted(y_frame.columns))

    # The CIFAR no-BN CNN has one divergent constructed activation; the paper
    # excludes that function from the continuous rank correlation (n=21).
    y_frame = y_frame.dropna(axis=0, how="any")
    y = y_frame.to_numpy(dtype=float)
    functions = list(y_frame.index)
    seeds = [int(s) for s in y_frame.columns]
    expected_n = 21 if experiment == "cifar10_nonorm15" else 22
    if len(functions) != expected_n:
        raise ValueError(
            f"{label}: expected {expected_n} finite constructed functions, found {len(functions)}. "
            "Check the run-outcome export and the constructed-panel membership."
        )
    if len(seeds) != 5:
        raise ValueError(f"{label}: expected five seed columns, found {seeds}.")
    if not np.isfinite(y).all():
        raise ValueError(f"Non-finite test accuracy remains after filtering in {label}.")

    x_ra = descriptors.loc[functions, "RA"].to_numpy(dtype=float)
    x_a25 = descriptors.loc[functions, "A25"].to_numpy(dtype=float)
    y_mean = np.round(y.mean(axis=1), 12)

    point_ra = float(spearmanr(x_ra, y_mean).statistic)
    point_a25 = float(spearmanr(x_a25, y_mean).statistic)
    tau_b = float(kendalltau(x_ra, y_mean, variant="b").statistic)

    rng = np.random.default_rng(seed)
    n_func, n_seed = y.shape
    function_idx = rng.integers(0, n_func, size=(draws, n_func))
    seed_idx = rng.integers(0, n_seed, size=(draws, n_seed))

    # Same sampled seed list is shared across all sampled functions in a draw.
    sampled_means = np.round(y[function_idx[:, :, None], seed_idx[:, None, :]].mean(axis=2), 12)
    ra_draws = spearman_rows(x_ra[function_idx], sampled_means)
    a25_draws = spearman_rows(x_a25[function_idx], sampled_means)
    delta_draws = ra_draws - a25_draws

    valid_ra = np.isfinite(ra_draws)
    valid_delta = np.isfinite(delta_draws)
    if valid_ra.sum() == 0 or valid_delta.sum() == 0:
        raise ValueError(f"All bootstrap replicates are undefined for {label}.")

    ra_ci = np.nanquantile(ra_draws, [.025, .975])
    delta_ci = np.nanquantile(delta_draws, [.025, .975])
    published = PUBLISHED[experiment]

    return {
        "experiment": experiment,
        "setting": label,
        "n_functions": n_func,
        "seeds": ";".join(map(str, seeds)),
        "point_spearman_RA": point_ra,
        "point_spearman_A025": point_a25,
        "point_delta_RA_minus_A025": point_ra - point_a25,
        "kendall_tau_b_RA": tau_b,
        "ra_ci_2_5": float(ra_ci[0]),
        "ra_ci_97_5": float(ra_ci[1]),
        "delta_ci_2_5": float(delta_ci[0]),
        "delta_ci_97_5": float(delta_ci[1]),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
        "undefined_RA_replicates": int((~valid_ra).sum()),
        "undefined_delta_replicates": int((~valid_delta).sum()),
        "published_tau_b_RA": published["tau_b"],
        "published_ra_ci_2_5": published["ra_lo"],
        "published_ra_ci_97_5": published["ra_hi"],
        "published_delta_ci_2_5": published["delta_lo"],
        "published_delta_ci_97_5": published["delta_hi"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10_000, help="Joint-bootstrap draws per setting (default: 10000).")
    parser.add_argument("--seed", type=int, default=20261101, help="Recorded bootstrap seed (default: 20261101).")
    parser.add_argument("--only", action="append", choices=[x[0] for x in SETTINGS], help="Run one setting; may be repeated.")
    parser.add_argument("--no-rebuild", action="store_true", help="Use existing generated run_outcomes/permutation files without rerunning the repository scripts.")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be a positive integer")

    GENERATED.mkdir(parents=True, exist_ok=True)
    if not args.no_rebuild:
        print("[1/3] Rebuilding per-run outcomes from the deposited experiment and epoch files...")
        run_script(ANALYSIS / "reproduce_rank_tables.py")
        print("[2/3] Reproducing the existing ten-setting permutation/Holm calculations...")
        run_script(ANALYSIS / "reproduce_added_uncertainty.py")

    outcomes_path = GENERATED / "run_outcomes.csv"
    descriptors_path = ROOT / "data/reference/original_panel_descriptors.csv"
    panels_path = ROOT / "data/function_panels.csv"
    permutation_path = GENERATED / "permutation_ten_settings.csv"
    for path in [outcomes_path, descriptors_path, panels_path, permutation_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input is missing: {path}\n"
                "Run without --no-rebuild or check the repository checkout."
            )

    outcomes = pd.read_csv(outcomes_path, low_memory=False, float_precision="round_trip")
    descriptors = pd.read_csv(descriptors_path, index_col=0, float_precision="round_trip").round(9)
    panels = pd.read_csv(panels_path).set_index("activation")["panel"]
    constructed = [name for name in descriptors.index if panels.get(name) == "constructed22"]
    if len(constructed) != 22:
        raise ValueError(f"Expected 22 constructed functions in function_panels.csv; found {len(constructed)}.")
    if not {"RA", "A25"}.issubset(descriptors.columns):
        raise ValueError("original_panel_descriptors.csv must contain RA and A25 columns.")
    if not {"experiment", "activation", "seed", "test_acc"}.issubset(outcomes.columns):
        raise ValueError("run_outcomes.csv must contain experiment, activation, seed, and test_acc columns.")

    permutation = pd.read_csv(permutation_path).set_index("experiment")
    selected = [x for x in SETTINGS if args.only is None or x[0] in set(args.only)]
    rows = []
    for i, (experiment, label) in enumerate(selected, start=1):
        print(f"[3/3] Bootstrapping {i}/{len(selected)}: {label}")
        if experiment not in permutation.index:
            raise ValueError(f"No reproduced permutation/Holm result found for {experiment}.")
        row = bootstrap_setting(outcomes, descriptors, constructed, experiment, label, args.draws, args.seed)
        row["permutation_spearman"] = float(permutation.loc[experiment, "spearman"])
        row["permutation_p"] = float(permutation.loc[experiment, "p"])
        row["holm_p"] = float(permutation.loc[experiment, "holm"])
        rows.append(row)

    result = pd.DataFrame(rows)
    table_cols = [
        "experiment", "setting", "n_functions", "kendall_tau_b_RA",
        "ra_ci_2_5", "ra_ci_97_5", "delta_ci_2_5", "delta_ci_97_5", "holm_p",
    ]
    result[table_cols].to_csv(GENERATED / "table9_recomputed.csv", index=False, float_format="%.12g")
    result.to_csv(GENERATED / "table9_published_comparison.csv", index=False, float_format="%.12g")

    metadata = {
        "script": "analysis/reproduce_table9_bootstrap.py",
        "master_seed": args.seed,
        "draws_per_setting": args.draws,
        "settings": [r["experiment"] for r in rows],
        "seed_policy": "numpy.default_rng(master_seed) reset independently for each setting",
        "resampling": "sample constructed functions with replacement; sample five seed labels with replacement and share that seed list across all sampled functions",
        "rank_ties": "average ranks",
        "descriptor_rounding_decimal_places": 9,
        "mean_test_accuracy_rounding_decimal_places": 12,
        "interval": "two-sided 95% percentile interval (2.5th and 97.5th nanquantiles)",
        "undefined_replicates": "omitted from percentile intervals and counted in output CSV",
    }
    (GENERATED / "table9_bootstrap_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("\nRecomputed Table 9:")
    print(result[table_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote: {GENERATED / 'table9_recomputed.csv'}")
    print(f"Wrote: {GENERATED / 'table9_published_comparison.csv'}")
    print(f"Wrote: {GENERATED / 'table9_bootstrap_metadata.json'}")


if __name__ == "__main__":
    main()
