# Supplementary Software - CONCORD

This repository contains the custom scripts used in the CONCORD workflow,
covering five stages of the pipeline:

1. **Nanopore read sampling** - Uniform-random subsampling of FASTQ files
   to a fixed number of reads.
2. **Denoising** - Per-locus base-call counting from aligned reads, with
   Q-score filtering, producing the editing-rate matrix used downstream.
3. **Decoding** - Converting editing rates to binary data and then to
   digital data, via Gaussian thresholding and unsupervised clustering.
4. **Clustering robustness** - How many populations local clustering needs
   to decode a small random-access query correctly.
5. **Error analysis** - Characterising the decoded bit errors and
   estimating the error-correction overhead needed to recover the data.

## 1. Nanopore Read Sampling (`Nanopore Read Sampling/`)

Subsamples exactly *K* reads uniformly at random from one or more FASTQ
or FASTQ.GZ files. Used in the paper to standardise read depth across
samples before alignment and downstream analysis.

* Self-contained Python 3 script - only the standard library is required.
* Accepts individual files, glob patterns, or a directory to scan.
* Deterministic via `--seed` (global) or `--per-file-seed` (path-derived).
* Preserves `.gz` compression on output by default.

Quick example (subsample 10 000 reads from every `.fastq.gz` in a folder):

```bash
python "Nanopore Read Sampling/subsample_fastq_k.py" \
  -k 10000 \
  --in-dir /path/to/raw_fastq \
  -o /path/to/subsamples \
  --seed 42
```

## 2. Denoising (`Denoising/`)

Walks through every read aligning to a list of requested loci on the
reference and tallies A / T / G / C calls at two Q-score tiers (below
the threshold, and at or above it). The above-threshold tally is used to
compute editing rates that feed into the Decoding step.

* Bash shell script.
* Inputs: one `.fasta` reference (with `.dict`), one `.bam` alignment
  (with `.bai`), a list of loci, and a Q-score threshold.
* Depends on `sam2tsv` from JVarkit
  (Lindenbaum, P. (2015). *figshare* - https://doi.org/10.6084/m9.figshare.1425030).
* Outputs a per-read details file and a per-locus summary file.

Quick example (loci 312, 807, 2058 at Q ≥ 20):

```bash
./Denoising/denoiser.sh \
  -R ./reference.fasta \
  -A ./alignment.bam \
  -L "312 807 2058" \
  -Q 20
```

See `Denoising/README.md` for setup (line endings, executable bit) and
the full input/output specification.

## 3. Decoding (`Decoding/`)

The Python scripts used for converting editing rates into binary data
and then into digital data, covering:

(i) Gaussian thresholding,

(ii) unsupervised clustering (local and global),

(iii) majority voting across clustering methods,

(iv) a decision-certainty layer based on class-conditional Gaussian
log-likelihood ratios for redundantly encoded data.

### Contents

| Script | Purpose |
| --- | --- |
| `GaussianThresholdComputing.py` | Fit class-conditional Gaussians on the training set and compute global + per-position intersection thresholds |
| `local_clustering.py` | Per-position unsupervised clustering (GMM / K-Means / DBSCAN / OPTICS / HDBSCAN / Mean-Shift) on new data |
| `global_clustering.py` | Pooled-across-positions version of the same clustering step |
| `majority_vote.py` | Per-bit majority vote across multiple binary prediction matrices |
| `threshold_scoring.py` | Two-Writer decision-certainty layer: combines log-likelihood ratios from CBE and ABE evidence into a posterior |

All scripts are self-contained command-line tools. Run any script with
`-h`/`--help` for the full list of arguments.

### Dependencies

* Python ≥ 3.9
* `numpy`
* `pandas`
* `scikit-learn`
* `hdbscan` (optional - only required if you want to use the HDBSCAN
  algorithm in `local_clustering.py` or `global_clustering.py`)

Install with:

```bash
pip install -r Decoding/requirements.txt
```

Or install manually:

```bash
pip install numpy pandas scikit-learn
pip install hdbscan   # optional
```

### Input file conventions

* **Rates CSV** - a comma-separated matrix with samples (reactions) as rows
  and encoding positions as columns. The first column is a row index
  (sample/reaction name), the first row is the header with position names.
  Values are editing rates as percentages in `[0, 100]`.
* **True-labels CSV** - same shape as the rates CSV, with values `0`
  (programmed unedited) or `1` (programmed edited). Required only for
  training the Gaussian thresholds.
* **Prediction CSVs** - same shape, values `0` or `1`, produced by the
  clustering scripts and consumed by `majority_vote.py`.

Rows and columns are aligned by name (index intersection), so column order
does not need to match exactly between files.

### Transforms

All scripts support a `--transform` flag. The transform is applied to the
editing-rate values before the statistical step (Gaussian fitting, clustering,
etc.). The default used in the paper is `ln1p_ln1p`, i.e. the shifted
double-log transformation

    y = ln(1 + ln(1 + x))

Available options:

| Flag value | Expression |
| --- | --- |
| `none` | identity |
| `logit` | stabilised logit on `x / 100` with an epsilon offset |
| `ln1p` | `ln(1 + x)` |
| `ln1p_ln1p` | `ln(1 + ln(1 + x))` - used in the paper |

### Running the decoding stage

Below are the commands used to produce the decoding results in the paper.
Replace file names with your own. All commands assume the rates CSV is named
`rates.csv`, the true-labels CSV (training only) is `true.csv`, and outputs
are written to the current directory.

#### 3.1 Train Gaussian thresholds (per Writer, on training data)

```bash
python Decoding/GaussianThresholdComputing.py \
  --rates rates_train.csv \
  --true  true_train.csv \
  --transform ln1p_ln1p \
  --out_json thresholds_CBE.json
```

Run this separately for each Writer (SpCas9-CBE and SpCas9-ABE), producing
`thresholds_CBE.json` and `thresholds_ABE.json`. Each JSON contains:

* `gaussian.global_thr` - a single threshold computed from the pooled data
* `gaussian.local_thrs` - a per-position threshold for each encoding position
* `gaussian.global_params`, `gaussian.local_params` - the fitted μ₀, σ₀, μ₁,
  σ₁, p₀, p₁ used to compute each threshold
* `positions` - the column order referenced by the local arrays

#### 3.2 Local clustering (per Writer, on new/unlabelled data)

Run each of the three algorithms used in the CONCORD majority vote:

```bash
python Decoding/local_clustering.py --rates rates_new.csv --algorithm GMM      --transform ln1p_ln1p --out_predictions preds_GMM.csv      --out_raw raw_GMM.csv      --out_params params_GMM.json
python Decoding/local_clustering.py --rates rates_new.csv --algorithm KMeans   --transform ln1p_ln1p --out_predictions preds_KMeans.csv   --out_raw raw_KMeans.csv   --out_params params_KMeans.json
python Decoding/local_clustering.py --rates rates_new.csv --algorithm HDBSCAN  --transform ln1p_ln1p --out_predictions preds_HDBSCAN.csv  --out_raw raw_HDBSCAN.csv  --out_params params_HDBSCAN.json
```

The remaining three algorithms (`DBSCAN`, `OPTICS`, `MeanShift`) are also
supported and were evaluated in the paper for comparison.

#### 3.3 Majority vote across clustering methods (per Writer)

```bash
python Decoding/majority_vote.py \
  --preds preds_GMM.csv preds_HDBSCAN.csv preds_KMeans.csv \
  --out_majority majority.csv \
  --out_counts   vote_counts.csv \
  --out_ties     ties.csv \
  --tie_rule zero
```

Available tie-break rules: `zero` (default), `one`, or `file` (uses the
values from a specified input file - pass `--tie_file <path>`).

#### 3.4 Global clustering (benchmark/comparison)

For the global-clustering benchmarks reported in the paper, all editing
rates are pooled across positions and clustered once:

```bash
python Decoding/global_clustering.py \
  --rates rates_new.csv \
  --algorithm OPTICS \
  --transform ln1p_ln1p \
  --out_predictions global_preds.csv \
  --out_raw         global_raw.csv \
  --out_params      global_params.json
```

#### 3.5 Decision-certainty layer (redundantly encoded data, two Writers)

For a single bit flagged as uncertain at encoding position `p`, where the
CBE reaction gave rate `x1` and the ABE reaction gave rate `x2`:

```bash
python Decoding/threshold_scoring.py \
  --json1 thresholds_CBE.json --x1 <rate_CBE> \
  --json2 thresholds_ABE.json --x2 <rate_ABE> \
  --position <position_name> \
  --prior_edited 0.5 --w1 1.0 --w2 1.0 \
  --prob_threshold 0.5 --gray_width 0.1 \
  --csv_out certainty_calls.csv --append
```

`--append` lets you accumulate all uncertain-bit calls into a single CSV.
The output CSV contains per-Writer posteriors under local and global
parameters, per-Writer log-likelihood ratios, the combined logit and
posterior, the gray-zone decision (`edited` / `unedited` / `ambiguous`),
and which Writer contributed the stronger evidence
(`|wᵢ · LLRᵢ|`, the larger one wins).

### Decoding output file summary

| File | Produced by | Contents |
| --- | --- | --- |
| `thresholds_*.json` | `GaussianThresholdComputing.py` | Global and per-position thresholds with fitted Gaussian parameters |
| `preds_*.csv` | `local_clustering.py`, `global_clustering.py` | Binary (0/1) predictions, shape `samples × positions` |
| `raw_*.csv` | `local_clustering.py`, `global_clustering.py` | Raw cluster labels (before mapping to binary); `-1` marks noise for density-based methods |
| `params_*.json` | `local_clustering.py`, `global_clustering.py` | Per-position algorithm parameters actually used |
| `majority.csv` | `majority_vote.py` | Consensus binary matrix |
| `vote_counts.csv` | `majority_vote.py` | Number of `1` votes per cell |
| `ties.csv` | `majority_vote.py` | `1` where votes were split, else `0` |
| `certainty_calls.csv` | `threshold_scoring.py` | Per-uncertain-bit posteriors and decisions |

### Notes on reproducibility

* All algorithms with a random component (`GMM`, `K-Means`) accept a
  `--random_state` argument, default `42`.
* The data-adaptive hyperparameter policies for DBSCAN, OPTICS, HDBSCAN, and
  Mean-Shift recompute parameters from the new dataset at inference time
  using the rules described in each script's module docstring.
* `GaussianThresholdComputing.py` is a **training** step and requires true
  labels; `local_clustering.py` and `global_clustering.py` are **inference**
  steps and do not.

## 4. Clustering Robustness (`Clustering_Robustness/`)

Local clustering (section 3.2) fits one model per position, so it needs
enough populations at that position to separate edited from unedited.
This analysis measures how decoding accuracy depends on that number when
only a few samples are retrieved. A query of *m* random-access (RAM)
samples (m = 1-6) is clustered together with *r* randomly drawn reference
populations at the same position, and only the *m* query bits are scored.
Each curve averages 100 random draws at every padding size.

* Uses `local_clustering.py` from section 3 unmodified (a copy is included
  so the folder runs on its own), with GMM, K-Means and HDBSCAN on
  `ln1p_ln1p`-transformed rates and a majority-vote consensus.
* Ships the compact sweep output, so every figure can be rebuilt in
  minutes without re-running any clustering.
* The full sweeps can be regenerated from the included scripts (a few
  hours on a workstation). They are deterministic: a rerun reproduces the
  shipped data exactly, independent of core count.

### Contents

| Path | Purpose |
| --- | --- |
| `Codes/ram_curve.py`, `Codes/ram_curve_by_m.py`, `Codes/by_m_m1.py` | Sweeps: query size m = 6, m = 2-5 and m = 1, padded with reference populations |
| `Codes/build_100draw_views.py` | Combines the three sweeps into `results/by_m_100draws_pLF*.csv.xz` |
| `Codes/plot_*.py`, `Codes/n_by_m.py` | Figures and the populations-needed tables |
| `Codes/run_nice.py` | Runs a sweep at idle priority so the machine stays usable |
| `Figures/` | All figures, one per Writer (`_pLF178`, `_pLF179`) |

### Dependencies

Python 3.13, with the versions pinned in `Clustering_Robustness/Codes/requirements.txt`
(adds `matplotlib` and `openpyxl` to the Decoding dependencies):

```bash
pip install -r Clustering_Robustness/Codes/requirements.txt
```

Quick example (rebuild the accuracy-by-query-size figure for one Writer):

```bash
cd Clustering_Robustness/Codes
python plot_by_m.py --writer 178
```

See `Clustering_Robustness/README.md` for every figure command, the
definitions used (m, padding, k), and the exact sweep settings
(`--draws 100 --pad-grid dense`; the script defaults differ).

## 5. Error Analysis (`Error_Analysis/`)

Two scripts that take the decoded bits from section 3 and compare them
with the programmed bits. The first describes the errors; the second
uses those error rates to estimate how much error-correction code (ECC)
overhead would be needed to recover the data.

* Both read the same input file (format below), so one file per Writer
  runs through both scripts.
* Both are deterministic via `--seed` (default `2026`).

### Contents

| Script | Purpose |
| --- | --- |
| `error_distribution.py` | Bit-error rate, false-negative and false-positive rates, a one-sided Fisher exact test for FNR > FPR, and a goodness-of-fit test of an independent, position-specific error model |
| `ecc_simulation.py` | Monte Carlo estimate of how often binary BCH and byte-wise Reed-Solomon codes of length 255 could correct every codeword, across a range of parity sizes, and the smallest overhead that meets each target recovery probability |

### Dependencies

* Python ≥ 3.9
* `numpy`
* `scipy` (only for `error_distribution.py`)

```bash
pip install -r Error_Analysis/requirements.txt
```

### Input file

A single CSV holding two binary tables side by side, separated by one
empty column:

```
sample_id,P1,P2,...,Pm,,sample_id,P1,P2,...,Pm
S1,1,0,...,1,,S1,1,0,...,0
S2,0,1,...,0,,S2,0,1,...,0
```

* Left table: programmed bits (ground truth). Right table: predicted bits,
  e.g. `majority.csv` from section 3.3.
* Position headers must match exactly in both tables, and the sample ID
  must match on every row. Every cell must be `0` or `1`.

### 5.1 Error distribution

```bash
python Error_Analysis/error_distribution.py errors_input.csv --simulations 20000
```

Prints to the console:

* the overall bit-error rate (BER), FNR (programmed `1` read as `0`) and
  FPR (programmed `0` read as `1`);
* a one-sided Fisher exact test of whether FNR exceeds FPR;
* the number of populations with 0, 1 and ≥ 2 errors, observed against
  the number expected if each position fails independently at its own
  rate (a Poisson-binomial model), with a parametric-bootstrap p-value.
  A large p-value means the data are consistent with independent errors;
  it does not show what causes them.

Writes `error_analysis_results.csv` (observed and expected number of
populations for each error count) to the current directory.

### 5.2 Error-correction overhead

```bash
python Error_Analysis/ecc_simulation.py errors_input.csv --trials 10000
```

The script estimates per-position FNR and FPR from the input (Jeffreys
smoothing, `--smoothing 0.5`, so a position with no observed errors is
not treated as error-free). It then encodes the programmed bits with each
code, flips bits independently at those rates and counts a trial as a
success when no codeword has more errors than the code is guaranteed to
correct. This is an estimate of guaranteed correctability, not an actual
decoder run, and it does not model correlated errors.

* BCH(255, k), binary, correcting t = 1-12 bit errors per codeword
  (`--bch-t-min`, `--bch-t-max`).
* RS(255, k) over GF(256), with 4-60 parity bytes in steps of 4
  (`--rs-parity-min`, `--rs-parity-max`, `--rs-parity-step`); a codeword
  fails when more than parity/2 bytes contain an error.
* `--file-bits N` simulates a file of N bits by repeating the programmed
  bits, so overhead can be estimated for a larger file than the input.
* `--codes bch` or `--codes rs` runs one family only (default `both`).

| Output | Contents |
| --- | --- |
| `ecc_results.csv` | One row per code: overhead, number of codewords, successful trials, recovery probability and its Wilson confidence interval |
| `ecc_overhead_thresholds.csv` | For each code family and target (`--targets`, default `0.95,0.99,0.999`), the lowest-overhead configuration that reaches it, by point estimate and by the lower confidence bound |

---

## License

This project is available under the MIT license.

## Acknowledgements

* National University of Singapore for research support.
* Anthropic Claude and OpenAI ChatGPT for code drafting, inline
  documentation, and the README. All code was designed, reviewed, tested,
  and validated by the authors, who accept full responsibility for its
  correctness.
