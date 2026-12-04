#!/usr/bin/env python3
"""Monte Carlo convergence check for a Table 9 paired-difference interval.

Uses exactly the same joint resampling scheme as analysis/reproduce_table9_bootstrap.py
(sample constructed functions with replacement; sample five seed labels with
replacement and share that seed list across all sampled functions; average ranks;
mean accuracy rounded to 12 decimals), but pools many more draws and computes the
percentile once.  It adds no functions or training seeds: it only measures how
stable the percentile endpoint is with respect to the Monte Carlo approximation.

Run from the repository root or any working directory:
    python analysis/reproduce_table9_bootstrap.py          # once, to build analysis/generated/
    python analysis/check_bootstrap_convergence.py         # Fashion BN35, 10,000,000 draws

Defaults reproduce the manuscript check: fashionmnist_bn35, 10,000,000 draws in
batches of 10,000, master seed 777.  Each batch uses its own child stream spawned
from numpy.random.SeedSequence(master_seed), so the result does not depend on the
batch order.  Runtime is about one to two minutes; memory use is about 100 MB.

Output: analysis/generated/bootstrap_convergence_<experiment>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_table9_bootstrap as t9  # noqa: E402  (shares ROOT, GENERATED, spearman_rows)


def load_inputs(experiment: str):
    outcomes_path = t9.GENERATED / "run_outcomes.csv"
    if not outcomes_path.exists():
        raise FileNotFoundError(
            f"{outcomes_path} not found. Run analysis/reproduce_table9_bootstrap.py first "
            "to rebuild the per-run outcomes."
        )
    outcomes = pd.read_csv(outcomes_path, low_memory=False, float_precision="round_trip")
    descriptors = pd.read_csv(
        t9.ROOT / "data/reference/original_panel_descriptors.csv", index_col=0, float_precision="round_trip"
    ).round(9)
    panels = pd.read_csv(t9.ROOT / "data/function_panels.csv").set_index("activation")["panel"]
    constructed = [n for n in descriptors.index if panels.get(n) == "constructed22"]

    frame = outcomes.loc[outcomes["experiment"].eq(experiment) & outcomes["activation"].isin(constructed)]
    y_frame = frame.pivot(index="activation", columns="seed", values="test_acc").reindex(constructed)
    y_frame = y_frame.reindex(columns=sorted(y_frame.columns)).dropna(axis=0, how="any")
    expected_n = 21 if experiment == "cifar10_nonorm15" else 22
    if len(y_frame) != expected_n or y_frame.shape[1] != 5:
        raise ValueError(f"Unexpected panel shape for {experiment}: {y_frame.shape}")
    functions = list(y_frame.index)
    return (
        y_frame.to_numpy(dtype=float),
        descriptors.loc[functions, "RA"].to_numpy(dtype=float),
        descriptors.loc[functions, "A25"].to_numpy(dtype=float),
    )


def pooled_delta(y, x_ra, x_a25, draws: int, batch: int, master_seed: int) -> np.ndarray:
    n_func, n_seed = y.shape
    children = np.random.SeedSequence(master_seed).spawn(draws // batch)
    out = np.empty(draws)
    for k, child in enumerate(children):
        rng = np.random.default_rng(child)
        function_idx = rng.integers(0, n_func, size=(batch, n_func))
        seed_idx = rng.integers(0, n_seed, size=(batch, n_seed))
        sampled_means = np.round(y[function_idx[:, :, None], seed_idx[:, None, :]].mean(axis=2), 12)
        out[k * batch:(k + 1) * batch] = (
            t9.spearman_rows(x_ra[function_idx], sampled_means)
            - t9.spearman_rows(x_a25[function_idx], sampled_means)
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", default="fashionmnist_bn35", choices=[x[0] for x in t9.SETTINGS])
    p.add_argument("--draws", type=int, default=10_000_000, help="Total pooled draws (default 10,000,000).")
    p.add_argument("--batch", type=int, default=10_000, help="Draws per batch (default 10,000).")
    p.add_argument("--seed", type=int, default=777, help="Master seed (default 777, as used in the manuscript).")
    args = p.parse_args()
    if args.draws % args.batch or args.draws < 10 * args.batch:
        p.error("--draws must be a multiple of --batch and at least 10 batches")

    y, x_ra, x_a25 = load_inputs(args.experiment)
    d = pooled_delta(y, x_ra, x_a25, args.draws, args.batch, args.seed)
    valid = d[np.isfinite(d)]

    # Monte Carlo error: spread of the 2.5th percentile across ten equal chunks of the pooled draws.
    chunk = len(d) // 10
    chunk_q = [float(np.nanquantile(d[i * chunk:(i + 1) * chunk], .025)) for i in range(10)]
    p_le0 = float((valid <= 0).mean())
    result = {
        "experiment": args.experiment,
        "draws": args.draws,
        "batch_size": args.batch,
        "master_seed": args.seed,
        "seed_policy": "numpy.random.SeedSequence(master_seed).spawn(draws // batch); one default_rng per batch",
        "undefined_replicates": int((~np.isfinite(d)).sum()),
        "delta_ci_2_5": float(np.quantile(valid, .025)),
        "delta_ci_97_5": float(np.quantile(valid, .975)),
        "share_delta_at_or_below_zero": p_le0,
        "share_delta_at_or_below_zero_mc_se": float(np.sqrt(p_le0 * (1 - p_le0) / len(valid))),
        "delta_ci_2_5_by_tenth": chunk_q,
        "delta_ci_2_5_mc_se_of_pooled_estimate": float(np.std(chunk_q, ddof=1) / np.sqrt(10)),
        "reported_10000_draw_delta_ci_2_5": None,
    }
    ref = t9.ANALYSIS / "table9_recomputed.csv"
    if ref.exists():
        row = pd.read_csv(ref).set_index("experiment")
        if args.experiment in row.index:
            result["reported_10000_draw_delta_ci_2_5"] = float(row.loc[args.experiment, "delta_ci_2_5"])

    t9.GENERATED.mkdir(parents=True, exist_ok=True)
    out = t9.GENERATED / f"bootstrap_convergence_{args.experiment}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nWrote: {out}")


if __name__ == "__main__":
    main()
