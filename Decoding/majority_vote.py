#!/usr/bin/env python3
import argparse
import json
import numpy as np
import pandas as pd
from typing import List

def main():
    parser = argparse.ArgumentParser(description="Majority vote across multiple 0/1 prediction CSVs")
    parser.add_argument("--preds", nargs="+", required=True,
                        help="Paths to prediction CSVs (same samples x positions, 0/1 values)")
    parser.add_argument("--out_majority", required=True, help="Path to write majority.csv")
    parser.add_argument("--out_counts", required=True, help="Path to write vote_counts.csv")
    parser.add_argument("--out_ties", required=True, help="Path to write ties.csv")
    parser.add_argument("--tie_rule", default="zero", choices=["zero", "one", "file"],
                        help="Tie-break rule when votes are exactly split: zero=choose 0; one=choose 1; file=use a specified file")
    parser.add_argument("--tie_file", help="Path to one of the input CSVs to use when tie_rule=file")
    args = parser.parse_args()

    # Load all predictions
    dfs: List[pd.DataFrame] = []
    for p in args.preds:
        df = pd.read_csv(p, index_col=0)
        dfs.append(df)

    # Align on common index/columns (intersection to be safe)
    common_idx = dfs[0].index
    common_cols = dfs[0].columns
    for df in dfs[1:]:
        common_idx = common_idx.intersection(df.index)
        common_cols = common_cols.intersection(df.columns)
    if len(common_idx) == 0 or len(common_cols) == 0:
        raise ValueError("No overlapping samples/positions across input files.")

    dfs = [df.loc[common_idx, common_cols] for df in dfs]

    # Stack into 3D array: (n_files, n_samples, n_positions)
    arr = np.stack([d.to_numpy() for d in dfs], axis=0).astype(float)

    # Handle NaNs by treating them as abstentions (don’t count toward majority)
    valid_mask = np.isfinite(arr)
    arr_clean = np.where(valid_mask, arr, np.nan)

    # Count votes for 1 per cell (ignore NaNs)
    ones_count = np.nansum(arr_clean == 1, axis=0)
    zeros_count = np.nansum(arr_clean == 0, axis=0)
    total_valid = ones_count + zeros_count

    # Majority rule
    majority = np.where(ones_count > zeros_count, 1, 0)

    # Ties: ones_count == zeros_count and total_valid > 0
    ties = (ones_count == zeros_count) & (total_valid > 0)

    # Apply tie rule
    if np.any(ties):
        if args.tie_rule == "zero":
            pass  # already 0
        elif args.tie_rule == "one":
            majority = np.where(ties, 1, majority)
        elif args.tie_rule == "file":
            if not args.tie_file:
                raise ValueError("tie_rule=file requires --tie_file pointing to one of the inputs.")
            # Load the tie-breaker file and use its values on tied cells
            tie_df = pd.read_csv(args.tie_file, index_col=0).loc[common_idx, common_cols]
            tie_vals = tie_df.to_numpy()
            majority = np.where(ties, tie_vals, majority)
        else:
            raise ValueError("Unknown tie_rule")

    # Cells with no valid votes (all NaN across inputs): set to 0
    no_votes = (total_valid == 0)
    majority = np.where(no_votes, 0, majority)

    # Write outputs
    majority_df = pd.DataFrame(majority, index=common_idx, columns=common_cols)
    ones_df = pd.DataFrame(ones_count, index=common_idx, columns=common_cols)
    ties_df = pd.DataFrame(ties.astype(int), index=common_idx, columns=common_cols)

    majority_df.to_csv(args.out_majority)
    ones_df.to_csv(args.out_counts)
    ties_df.to_csv(args.out_ties)

    print(f"Wrote: {args.out_majority}, {args.out_counts}, {args.out_ties}")

if __name__ == "__main__":
    main()
