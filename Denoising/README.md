# Denoising

Screens through all the requested loci relative to the reference file individually, and outputs the counts of all the A/T/G/Cs from the read at the loci below or equal-and-above the set threshold Q-score.


## Contents

* `denoiser.sh` - the main shell script
* `README.md` - this file

## Inputs

The script takes the following arguments:

| Flag | Required | Description |
| --- | --- | --- |
| `-R` | yes | One `.fasta` reference file |
| `-A` | yes | One `.bam` alignment file |
| `-L` | yes | One space-separated list of loci (1-based, increasing order), e.g. `"312 807 2058"` |
| `-Q` | no  | Q-score threshold (default `0`, i.e. keep everything) |

The following files must also be present in the same directory as their
corresponding inputs:

* a `.dict` dictionary file alongside the `.fasta` reference
* a `.bai` alignment file alongside each `.bam` alignment files

## Dependencies

* `sam2tsv` from jvarkit
  (Lindenbaum, P. (2015). JVarkit: java-based utilities for
  bioinformatics. *figshare*. https://doi.org/10.6084/m9.figshare.1425030)

## Preparing the script

The script must be a Unix-format executable. On a fresh system this means:

```bash
# (one-time) install dos2unix on Ubuntu
sudo apt install dos2unix

# convert line endings and make executable unix file
dos2unix ./denoiser.sh
chmod +x denoiser.sh
```

## Outputs

* `OUTPUT_FILE` - that contains all the details
* `SUMMARY_FILE` - that summaries the results, for above_and_equal_qScore ONLY!

## Example
To look at loci 312, 807 and 2058 individually, for qScore above 20, run the following line:


```bash
./denoiser.sh \
  -R ./reference.fasta \
  -A ./alignment.bam \
  -L "312 807 2058" \
  -Q 20
```
