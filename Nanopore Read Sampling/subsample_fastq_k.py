#!/usr/bin/env python3
import argparse
import gzip
import hashlib
import random
import sys
from pathlib import Path
from typing import Iterator, Tuple, TextIO, Union, Set, List, Optional
import glob
import os

def open_maybe_gzip(path: Union[str, Path], mode: str = "rt") -> TextIO:
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, mode)
    return open(path, mode)

def open_out(path: Union[str, Path]) -> TextIO:
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "wt")
    return open(path, "wt")

def iter_fastq_records(handle: TextIO) -> Iterator[Tuple[str, str, str, str]]:
    while True:
        h = handle.readline()
        if not h:
            return
        s = handle.readline()
        p = handle.readline()
        q = handle.readline()
        if not q:
            return
        yield (h, s, p, q)

def count_fastq_reads(path: Union[str, Path]) -> int:
    n_lines = 0
    with open_maybe_gzip(path, "rt") as fh:
        for _ in fh:
            n_lines += 1
    if n_lines % 4 != 0:
        sys.stderr.write(
            f"Warning: {path} has {n_lines} lines (not divisible by 4). "
            "Proceeding with floor(N/4).\n"
        )
    return n_lines // 4

def write_record(out: TextIO, rec: Tuple[str, str, str, str]):
    out.write(rec[0]); out.write(rec[1]); out.write(rec[2]); out.write(rec[3])

def choose_seed(global_seed: int, per_file: bool, file_path: Union[str, Path]) -> int:
    if not per_file:
        return global_seed
    h = hashlib.md5(str(file_path).encode("utf-8")).hexdigest()[:8]
    return int(h, 16)

def strip_fastq_extensions(name: str) -> str:
    base = name
    if base.lower().endswith(".gz"):
        base = base[:-3]
    lower = base.lower()
    if lower.endswith(".fastq"):
        base = base[: -len(".fastq")]
    elif lower.endswith(".fq"):
        base = base[: -len(".fq")]
    return base

def build_output_path(input_path: Path, out_dir: Path, k: int, preserve_gz: bool,
                      mirror_structure: bool, in_dir: Optional[Path]) -> Path:
    rel: Union[Path, str]
    if mirror_structure and in_dir is not None:
        try:
            rel = input_path.relative_to(in_dir)
        except Exception:
            rel = input_path.name
    else:
        rel = input_path.name

    rel_name = rel.name if isinstance(rel, Path) else rel
    base = strip_fastq_extensions(rel_name)
    if base == "":
        base = input_path.stem or "sample"

    gz = input_path.name.lower().endswith(".gz") if preserve_gz else False
    out_rel_parent = rel.parent if (mirror_structure and isinstance(rel, Path)) else Path()
    out_parent = out_dir / out_rel_parent
    out_parent.mkdir(parents=True, exist_ok=True)

    out_name = f"{base}.subsample_{k}.fastq"
    if gz:
        out_name += ".gz"
    return out_parent / out_name

def find_inputs_from_patterns(patterns: List[str], recursive: bool) -> List[Path]:
    files: List[Path] = []
    for pat in patterns:
        matches = glob.glob(pat, recursive=recursive)
        files.extend(Path(m) for m in matches if Path(m).is_file())
    seen = set()
    ordered: List[Path] = []
    for p in files:
        if p not in seen:
            ordered.append(p)
            seen.add(p)
    return ordered

def scan_dir_for_fastq(in_dir: Path, recursive: bool) -> List[Path]:
    files: List[Path] = []
    if recursive:
        for root, _, fnames in os.walk(in_dir):
            for fn in fnames:
                name = fn.lower()
                if name.endswith(".fastq") or name.endswith(".fq") or \
                   name.endswith(".fastq.gz") or name.endswith(".fq.gz"):
                    files.append(Path(root) / fn)
    else:
        patterns = ["*.fastq", "*.fq", "*.fastq.gz", "*.fq.gz",
                    "*.FASTQ", "*.FQ", "*.FASTQ.GZ", "*.FQ.GZ"]
        for pat in patterns:
            files.extend(in_dir.glob(pat))
        files = [p for p in files if p.is_file()]
    seen = set()
    ordered: List[Path] = []
    for p in files:
        if p not in seen:
            ordered.append(p)
            seen.add(p)
    return ordered

def subsample_one_file(input_path: Path, k: int, out_path: Path, seed: int) -> Tuple[int, int]:
    rng = random.Random(seed)
    total = count_fastq_reads(input_path)
    if total == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        open_out(out_path).close()
        sys.stderr.write(f"{input_path}: Input has zero reads. Wrote empty output.\n")
        return 0, 0

    k_eff = min(k, total)
    if k_eff < k:
        sys.stderr.write(f"{input_path}: Requested K={k} exceeds total reads N={total}. "
                         f"Will output K={k_eff} (all reads).\n")

    if k_eff == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        open_out(out_path).close()
        sys.stderr.write(f"{input_path}: Requested K=0. Wrote empty output.\n")
        return total, 0

    selected_indices: Set[int] = set(rng.sample(range(total), k_eff))

    kept = 0
    idx = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open_maybe_gzip(input_path, "rt") as fh, open_out(out_path) as out:
        for rec in iter_fastq_records(fh):
            if idx in selected_indices:
                write_record(out, rec)
                kept += 1
            idx += 1

    sys.stderr.write(f"{input_path}: Total reads: {total}. Selected: {kept}. -> {out_path}\n")
    return total, kept

def parse_args():
    ap = argparse.ArgumentParser(
        description="Subsample exactly K reads uniformly at random from one or more FASTQ/FASTQ.GZ files."
    )
    ap.add_argument("-k", "--num-reads", type=int, required=True,
                    help="Number of reads to select (K) per input file.")
    ap.add_argument("-o", "--out-dir", default="subsamples",
                    help="Output directory for subsampled files (default: subsamples).")
    ap.add_argument("--preserve-gz", action="store_true", default=True,
                    help="Preserve .gz compression if the input was gzipped (default: enabled).")
    ap.add_argument("--no-preserve-gz", dest="preserve_gz", action="store_false",
                    help="Do not preserve gz; always write plain .fastq.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Global seed (used if --per-file-seed is not set).")
    ap.add_argument("--per-file-seed", action="store_true",
                    help="Derive a deterministic seed per file from its path (overrides --seed per file).")
    ap.add_argument("--in-dir", type=str,
                    help="Input directory to scan for FASTQ files.")
    ap.add_argument("--recursive", action="store_true",
                    help="Recursively scan --in-dir.")
    ap.add_argument("--mirror-structure", action="store_true",
                    help="Mirror the input directory structure under the output directory (only if --in-dir is used).")
    ap.add_argument("inputs", nargs="*",
                    help="Input files or glob patterns (e.g., '*.fastq.gz').")
    return ap.parse_args()

def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs: List[Path] = []
    in_dir: Optional[Path] = None

    if args.in_dir:
        in_dir = Path(args.in_dir).resolve()
        if not in_dir.exists():
            sys.stderr.write(f"Error: --in-dir {in_dir} does not exist.\n")
            sys.exit(2)
        inputs = scan_dir_for_fastq(in_dir, recursive=args.recursive)
        if not inputs:
            sys.stderr.write(f"No FASTQ files found under {in_dir} (recursive={args.recursive}).\n")
            sys.exit(0)
    else:
        if not args.inputs:
            sys.stderr.write("Error: Provide input files/globs, or use --in-dir.\n")
            sys.exit(2)
        inputs = find_inputs_from_patterns(args.inputs, recursive=args.recursive)
        if not inputs:
            sys.stderr.write("No inputs matched the provided patterns.\n")
            sys.exit(0)

    total_files = len(inputs)
    sys.stderr.write(f"Found {total_files} input file(s).\n")

    n_ok = 0
    for inp in inputs:
        try:
            seed = choose_seed(args.seed, args.per_file_seed, inp)
            out_path = build_output_path(
                input_path=inp,
                out_dir=out_dir,
                k=args.num_reads,
                preserve_gz=args.preserve_gz,
                mirror_structure=args.mirror_structure and (in_dir is not None),
                in_dir=in_dir,
            )
            subsample_one_file(inp, args.num_reads, out_path, seed)
            n_ok += 1
        except KeyboardInterrupt:
            sys.stderr.write("\nInterrupted by user.\n")
            sys.exit(130)
        except Exception as e:
            sys.stderr.write(f"Error processing {inp}: {e}\n")

    sys.stderr.write(f"Done. Processed {n_ok}/{total_files} file(s).\n")

if __name__ == "__main__":
    main()
