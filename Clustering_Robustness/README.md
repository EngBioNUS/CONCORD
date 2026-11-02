# Clustering Robustness

How many populations does local clustering need to decode a random-access (RAM)
query correctly? This folder holds the code, data and figures for that analysis:
for a query of `m` RAM samples (m = 1..6), each position is clustered together with
`r` randomly drawn reference populations from the Voyager pool, and only the `m`
RAM bits are scored.

## Layout

```
Clustering_Robustness/
├── Clustering_Robustness.pptx      slides of the figures
├── Figures/                        every figure, one per Writer (_pLF178, _pLF179)
└── Codes/
    ├── *.py                        analysis and plotting scripts
    ├── requirements.txt            pinned package versions
    ├── Voyager17[89].csv           reference pool (rates, samples x positions)
    ├── Voyager17[89]_RAM.csv       RAM samples (rates)
    ├── Voyager17[89]_RAM_ground_truth.csv   programmed bits of the RAM samples
    ├── results/                    stored sweep output the figures read
    └── old_100draw_voyager/        stored RAM-curve sweep (all six RAM samples + padding)
```

## Setup

Python 3.13. From `Codes/`:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; .venv/bin/python on macOS/Linux
```

Run every script from inside `Codes/`; they read and write paths relative to it.

## Rebuild the figures (minutes)

Every figure is built from the stored sweep output, so no clustering is re-run:

```bash
cd Codes
for w in 178 179; do
  python plot_by_m.py --writer $w
  for p in blue colour; do
    python plot_by_m_positions.py --writer $w --palette $p --panel positions
    python plot_by_m_positions.py --writer $w --palette $p --panel pooled
  done
  python plot_algorithms.py --writer $w
done
python n_by_m.py
```

Output goes to `Codes/results/`. Copy the PNGs to `Figures/` to replace the shipped ones.

| Figure | Script | Reads | Shows |
|---|---|---|---|
| `by_m_pLF*` | `plot_by_m.py` | `results/by_m_100draws_pLF*.csv.xz` | accuracy vs total populations, one panel per m, bits split into mixed / all-'0' / all-'1' columns |
| `by_m_positions_{blue,colour}_pLF*` | `plot_by_m_positions.py --panel positions` | same | one panel per target position, one curve per m, min-max band across draws |
| `by_m_pooled_{blue,colour}_pLF*` | `plot_by_m_positions.py --panel pooled` | same | all positions pooled, one curve per m |
| `algorithms_pLF*` | `plot_algorithms.py` | `old_100draw_voyager/ram_curve_pLF*_voyager_100draws.csv` | GMM, KMeans, HDBSCAN and the majority-vote consensus, pooled |
| `n_by_m_pLF*`, `n_by_m_k_pLF*` | `n_by_m.py` | `results/by_m_100draws_pLF*.csv.xz` | populations needed per m, pooled and per position, split by k |

`n_by_m.py` also writes `results/n_by_m_tables.xlsx` (every value behind those bar charts)
and `results/n_by_m_summary.csv`. `blue` is a single-hue ramp over m; `colour` uses the
Okabe-Ito colour-blind-safe palette.

## Definitions

- **m** - number of RAM samples in the query (6 are available per Writer).
- **padding** - reference populations from the Voyager pool, drawn at random at the same
  position and clustered alongside the query. They are never scored.
- **n** - total populations clustered, `m + padding`.
- **k** - true '1's among the six RAM samples at a position. When the m queried bits are all
  '0' or all '1', clustering has to split a single class and at least one bit is necessarily
  wrong.
- **reaches 1.000** - the smallest n from which accuracy is 1.000 and stays 1.000 at every
  larger n measured. It is set by the single worst draw above it, so it is noisy per position;
  read it alongside the curves.
- Every curve averages 100 random padding draws at **every integer** padding size. At n = m
  (no padding) every subset of size m is enumerated instead.

Clustering is `local_clustering.py`: one 1-D model per position, hyperparameters derived from
that position's own data, GMM / KMeans / HDBSCAN on `ln1p_ln1p`-transformed rates, consensus by
majority vote.

## Regenerate the sweep data (hours)

The stored files in `results/` and `old_100draw_voyager/` came from three sweeps. Run them
through `run_nice.py`, which drops the job to idle priority so the machine stays usable:

```bash
cd Codes
for w in 178 179; do
  # m = 6: all six RAM samples + padding, per algorithm (~10 min/Writer on 38 cores)
  python run_nice.py ram_curve.py     --writer $w --references voyager --draws 100 --pad-grid dense --out sweeps
  # m = 2..5 (~45 min/Writer)
  python run_nice.py ram_curve_by_m.py --writer $w --references voyager --draws 100 --pad-grid dense
  # m = 1 (~16 min/Writer on 24 cores)
  python run_nice.py by_m_m1.py       --writer $w
done
mv results/by_m_pLF17?.csv sweeps/
python build_100draw_views.py --old sweeps    # -> results/by_m_100draws_pLF*.csv.xz (overwrites the shipped copy)
```

- **Pass `--draws 100 --pad-grid dense` explicitly.** The defaults (`--draws 25` for
  `ram_curve.py`, `--pad-grid log` for both) give a coarser design that does not match the
  figures.
- `--references voyager` is enough: each reference pool is seeded independently, so the Voyager
  rows come out the same as in the original run, which also swept a training-set pool that is
  not shipped here.
- `ram_curve_pLF*.csv` written to `sweeps/` is the pooled per-algorithm table; it is what
  `old_100draw_voyager/ram_curve_pLF*_voyager_100draws.csv` stores.
- The raw sweep CSVs are ~230 MB per Writer and the m = 1 output ~35 MB, too large for the
  repository, so only `results/by_m_100draws_pLF*.csv.xz` (the compact form every figure reads,
  ~2 MB) is shipped. Run `by_m_m1.py` before `build_100draw_views.py`: without its output the
  build leaves m = 1 out and says so.
- The sweeps are deterministic: every random choice is drawn up front and each block carries
  its own seed, so the output does not depend on `--jobs` or core count, and a rerun reproduces
  the shipped data exactly.
- `--jobs` defaults to about 80% of the cores. The times above are for a 24-38 core
  workstation; expect several times longer on a laptop.

## Data notes

- All rate files are samples x positions with the sample ID in the first column.
- The Voyager files number positions 1..N after unused cassette positions were removed;
  the RAM and ground-truth files keep the true cassette numbering, with gaps.
  `concord_io.load()` maps both onto true positions. Always load rate files through it -
  joining them by column name silently misaligns every position after the first gap.
