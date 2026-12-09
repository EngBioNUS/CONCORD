#!/usr/bin/env python3
"""Analyze binary programmed/predicted matrices in a two-table CSV.

Usage: python error_analysis.py input.csv
Output: error_analysis_results.csv in the current working directory.

CSV layout: sample_id, position_1,...,position_m, [blank], sample_id,
            position_1,...,position_m
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact


def load_data(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError('Input CSV is empty')
    header = rows[0]
    separators = [i for i, value in enumerate(header) if not value.strip()]
    if len(separators) != 1:
        raise ValueError('Expected one blank separator column between the two tables')
    s = separators[0]
    left_labels = header[1:s]
    right_labels = header[s + 2:]
    if not left_labels or left_labels != right_labels:
        raise ValueError('Position labels must match and must not be empty')
    programmed, predicted = [], []
    for line, row in enumerate(rows[1:], start=2):
        if not any(value.strip() for value in row):
            continue
        if len(row) != len(header):
            raise ValueError(f'Incorrect column count on line {line}')
        if row[0] != row[s + 1]:
            raise ValueError(f'Sample IDs differ on line {line}')
        left, right = row[1:s], row[s + 2:]
        if any(value not in ('0', '1') for value in left + right):
            raise ValueError(f'Nonbinary or missing value on line {line}')
        programmed.append([int(value) for value in left])
        predicted.append([int(value) for value in right])
    if not programmed:
        raise ValueError('No data rows found')
    return np.asarray(programmed, dtype=np.int8), np.asarray(predicted, dtype=np.int8)


def poisson_binomial_pmf(probabilities):
    pmf = np.array([1.0])
    for probability in probabilities:
        pmf = np.convolve(pmf, [1 - probability, probability])
    return pmf


def deviance(observed, expected):
    positive = observed > 0
    if np.any(expected[positive] == 0):
        return float('inf')
    return float(2 * np.sum(observed[positive] * np.log(observed[positive] / expected[positive])))


def grouped(values):
    return np.array([values[0], values[1], values[2:].sum()])


def main():
    parser = argparse.ArgumentParser(description='Binary error analysis using a Poisson-binomial model.')
    parser.add_argument('input_csv', type=Path, help='CSV with programmed and predicted bit tables')
    parser.add_argument('--simulations', type=int, default=20000, help='Bootstrap simulations (default: 20000)')
    parser.add_argument('--seed', type=int, default=2026, help='Random seed (default: 2026)')
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error('--simulations must be positive')

    a, b = load_data(args.input_csv)
    errors = a != b
    n, m = a.shape
    counts = errors.sum(axis=1)
    probabilities = errors.mean(axis=0)
    observed = np.bincount(counts, minlength=m + 1)
    expected = n * poisson_binomial_pmf(probabilities)
    obs3, exp3 = grouped(observed), grouped(expected)
    statistic = deviance(obs3, exp3)

    rng = np.random.default_rng(args.seed)
    exceed = 0
    for _ in range(args.simulations):
        simulated = rng.random((n, m)) < probabilities
        sim_counts = np.bincount(simulated.sum(axis=1), minlength=m + 1)
        sim_probabilities = simulated.mean(axis=0)
        sim_expected = n * poisson_binomial_pmf(sim_probabilities)
        if deviance(grouped(sim_counts), grouped(sim_expected)) >= statistic - 1e-12:
            exceed += 1
    p_gof = (exceed + 1) / (args.simulations + 1)

    n1, n0 = int((a == 1).sum()), int((a == 0).sum())
    fn = int(((a == 1) & (b == 0)).sum())
    fp = int(((a == 0) & (b == 1)).sum())
    if n1 and n0:
        odds, p_bias = fisher_exact([[fn, n1 - fn], [fp, n0 - fp]], alternative='greater')
    else:
        odds, p_bias = float('nan'), float('nan')

    print(f'Populations: {n}; positions: {m}; bits: {n*m}')
    print(f'Errors: {errors.sum()} | overall BER: {errors.mean():.6%}')
    print(f'False negatives: {fn}/{n1} = {fn/n1:.6%}' if n1 else 'False negatives: N/A (no programmed 1s)')
    print(f'False positives: {fp}/{n0} = {fp/n0:.6%}' if n0 else 'False positives: N/A (no programmed 0s)')
    print(f'Fisher exact one-sided (FNR > FPR): p={p_bias:.6g}; odds ratio={odds:.4g}')
    print('Poisson-binomial observed/expected:')
    for label, o, e in zip(['0', '1', '>=2'], obs3, exp3):
        print(f'  {label}: {o} / {e:.3f}')
    print(f'Grouped deviance: {statistic:.5f}; parametric-bootstrap p={p_gof:.6g} ({args.simulations} simulations)')
    print('NOTE: Goodness-of-fit tests the position-specific independent-error model, not causality.')

    output = Path('error_analysis_results.csv')
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['errors_per_population', 'observed_populations', 'expected_populations_poisson_binomial'])
        for k in range(m + 1):
            writer.writerow([k, int(observed[k]), float(expected[k])])
    print(f'Saved {output.resolve()}')


if __name__ == '__main__':
    main()
