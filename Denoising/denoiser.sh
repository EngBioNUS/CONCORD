#!/bin/bash


### Notes to self:
## Before running script, convert to unix file:
# sudo apt install dos2unix
# dos2unix ./denoiser.sh
## And make the script executable with:
# chmod +x denoiser.sh
## Then run script with example, to look at loci 312, 807 and 2058 individually, for qScore above 20:
# ./denoiser.sh -R ./reference.fasta -A ./alignment.bam -L "312 807 2058" -Q 20

### The script takes in as variables:
## 1. ONE .fasta reference file
## 2. ONE .bam alignment file
## 3. ONE list of loci in numerals to look at, in space seperated string format, in increasing size, e.g."312 807 2058"
## 4. ONE qScore in numerals to filter out at the positions of interest (optional, default=0 [everything is kept])

### Also needed are:
## 1. ONE .dict dictionary file for the .fasta reference
## 2. ONE .bai alignment file for each of the .bam alignment files
### ALL the above should all be present in the same directory

### Dependencies:
## 1. sam2tsv from jvarkit (Lindenbaum, Pierre (2015): JVarkit: java-based utilities for Bioinformatics. figshare. http://dx.doi.org/10.6084/m9.figshare.1425030)

### The script outputs:
## 1. ONE OUTPUT_FILE that contains all the details
## 2. ONE SUMMARY_FILE that summaries the results, for above_and_equal_qScore ONLY!

### Defining variables and "admin" stuff:
## Initialize variables to store the input files and qScore threshold (default 0 if not given)
REFERENCE_FASTA=""
ALIGNMENT_BAM=""
LOCI_LIST=""
QSCORE_THRESHOLD=0

## Parse command-line options using getopts
while getopts "R:A:L:Q:" opt; do
  case $opt in
    R)
      REFERENCE_FASTA="$OPTARG"
      ;;
    A)
      ALIGNMENT_BAM="$OPTARG"
      ;;
    L)
      LOCI_LIST="$OPTARG"
      ;; # e.g. "312 807 2058"
    Q)
      QSCORE_THRESHOLD="$OPTARG"
      ;;
    \?)
      echo "Invalid option: -$OPTARG" >&2
      exit 1
      ;;
    :)
      echo "Option -$OPTARG requires an argument." >&2
      exit 1
      ;;
  esac
done

## Check if both reference file and alignment file are provided
if [ -z "$REFERENCE_FASTA" ] || [ -z "$ALIGNMENT_BAM" ] || [ -z "$LOCI_LIST" ]; then
    echo "Usage: $0 -R <reference.fasta> -A <alignment.bam> -L <list of loci in reference file, as a space-seperated string, e.g. \"312 807 2058\" (index starting from 1)> -Q <qScore filter (optional)>"
    exit 1
fi

## Check if results directory exists, if not, create it to store our results
RESULTS_DIR="./results"
if [ ! -d "$RESULTS_DIR" ]; then
    mkdir -p "$RESULTS_DIR"
fi

## Define output file
OUTPUT_FILE="${RESULTS_DIR}/$(basename "${ALIGNMENT_BAM%.bam}_results_denoiser_qScore_${QSCORE_THRESHOLD}.txt")"
## Define summary file 
SUMMARY_FILE="${RESULTS_DIR}/$(basename "${ALIGNMENT_BAM%.bam}_summary_denoiser_qScore_${QSCORE_THRESHOLD}.txt")"

echo "Processing multiple loci: {$LOCI_LIST}"
echo "Output file: ${OUTPUT_FILE}"

### Processing:
## Run sam2tsv and process the output
java -jar ~/jvarkit/dist/jvarkit.jar sam2tsv -R "$REFERENCE_FASTA" "$ALIGNMENT_BAM" | \
# Convert all qScore in $7 from ASCII to numerals
perl -pe 'my @cols = split(/\t/); $cols[6] = ord($cols[6])-33 if $. > 1; $_ = join("\t", @cols);' | \
# Block 1: To obtain table of base_loci, read_name
awk -v QSCORE_THRESHOLD="$QSCORE_THRESHOLD" -v LOCI_LIST="$LOCI_LIST" -v SUMMARY_FILE="$SUMMARY_FILE" -F "\t" '
    BEGIN {
        OFS = "\t";
        # To split the space-seperated string into a list in AWK.
        split(LOCI_LIST, loci_arr, " ");
        prev_read_id = "";

        # Because we are going to use these as an "array of arrays"!!! These individual arrays are going to contain arrays
        # Instead of scalar variables!
        # Defensive initialization of all nested arrays
        for (l in loci_arr) {
            L = loci_arr[l];
            dummy = "__init__";

            loci_Abelow[L][dummy] = 0; delete loci_Abelow[L][dummy];
            loci_Tbelow[L][dummy] = 0; delete loci_Tbelow[L][dummy];
            loci_Gbelow[L][dummy] = 0; delete loci_Gbelow[L][dummy];
            loci_Cbelow[L][dummy] = 0; delete loci_Cbelow[L][dummy];

            loci_Aeq[L][dummy] = 0; delete loci_Aeq[L][dummy];
            loci_Teq[L][dummy] = 0; delete loci_Teq[L][dummy];
            loci_Geq[L][dummy] = 0; delete loci_Geq[L][dummy];
            loci_Ceq[L][dummy] = 0; delete loci_Ceq[L][dummy];

            loci_base[L][dummy] = ""; delete loci_base[L][dummy];
        }           
    }    
    {
    if (NR == 1) next;
    $6 = toupper($6);
    $9 = toupper($9);

    read_id = $1;
    sam_flag = $2;

    ## Track the order of read IDs and create unique keys
    # First time see this readID and is not a supplementary alignment (2048 and 2064) -- not in seen, and not prevID:
    # Assume it is a primary alignment if not supplementary.
    if (!(read_id in seen) && (read_id != prev_read_id) && (sam_flag != 2048 && sam_flag != 2064)) {
        read_order[order_count++] = read_id;
        unique_key = read_id;
        seen[read_id] = 1;

    } 
    # Second or more time see this readID in a new place and is not a supplementary alignment (2048 and 2064) -- in seen, and not prevID:
    else if (((read_id in seen) && (read_id != prev_read_id) && (sam_flag != 2048 && sam_flag != 2064)) || ((read_id in seen) && (read_id == prev_read_id) && (($5 != (prev_read_pos + 1)) && ($5 != ".")) && (sam_flag != 2048 || sam_flag != 2064))) {
        append_id = seen[read_id];
        unique_key = read_id "-dup" append_id;
        read_order[order_count++] = unique_key;
        seen[read_id]++;

        # Just in case there are Hardclipped bases (CIGAR H) in the dupplicated primary aligment.
        if ($5 == "."){
            prev_read_pos = -1;
        }

    } 
    # if read-ID belongs to a supplementary alignment (0x800), SAM FLAG 2048 and 2064
    # if seen before, but far away; and if seen before and is directly after the primary alignment; if not seen before, the supplementary alignemnt appeared before the primary.
    else if (((read_id in seen) && (read_id != prev_read_id) && (sam_flag == 2048 || sam_flag == 2064)) || ((read_id in seen) && (read_id == prev_read_id) && (($5 != (prev_read_pos + 1)) && ($5 != ".")) && (sam_flag == 2048 || sam_flag == 2064)) || (!(read_id in seen) && (read_id != prev_read_id) && (sam_flag == 2048 || sam_flag == 2064))) {
        append_id = seen[read_id];
        unique_key = read_id "-supp" append_id;
        read_order[order_count++] = unique_key;
        seen[read_id]++;

        # Since supplementary alignments tend to have HARD clips (CIGAR H), where $5 starts with "." instead of 0
        if ($5 == "."){
            prev_read_pos = -1;
        }

    }

    ## To reset prev_read_id for the next line 
    prev_read_id = read_id;
    prev_sam_flag = sam_flag;
    if ($5 != "."){
        prev_read_pos = $5;    
    }     

    ## Aggregate Loci Bases and count
    # Loop over loci and record base info using unique_key
    # Initialisation of associative arrays
    for (l in loci_arr) {
        L = loci_arr[l];
        if ($10 == "M" && $8 == L) {
            loci_base[L][unique_key] = $6;
            ref_base[L] = $9;
            if ($7 >= QSCORE_THRESHOLD) {
                if ($6 == "A") loci_Aeq[L][unique_key]++;
                else if ($6 == "T") loci_Teq[L][unique_key]++;
                else if ($6 == "G") loci_Geq[L][unique_key]++;
                else if ($6 == "C") loci_Ceq[L][unique_key]++;
            } else {
                if ($6 == "A") loci_Abelow[L][unique_key]++;
                else if ($6 == "T") loci_Tbelow[L][unique_key]++;
                else if ($6 == "G") loci_Gbelow[L][unique_key]++;
                else if ($6 == "C") loci_Cbelow[L][unique_key]++;
            }
        }
    }
} 
END {
    # Print header
    printf "Read-name";
    for (l in loci_arr) {
        L = loci_arr[l];
        printf "\tLoci%s_Base\tLoci%s_RefBase", L, L;
        printf "\tLoci%s_A_belowQ\tLoci%s_T_belowQ\tLoci%s_G_belowQ\tLoci%s_C_belowQ", L, L, L, L;
        printf "\tLoci%s_A_eqAboveQ\tLoci%s_T_eqAboveQ\tLoci%s_G_eqAboveQ\tLoci%s_C_eqAboveQ", L, L, L, L;
    }
    print "";

    # Initialize sum holders
    for (l in loci_arr) {
    L = loci_arr[l];
    sum_Abelow[L] = 0;
    sum_Tbelow[L] = 0;
    sum_Gbelow[L] = 0;
    sum_Cbelow[L] = 0;

    sum_Aeq[L] = 0;
    sum_Teq[L] = 0;
    sum_Geq[L] = 0;
    sum_Ceq[L] = 0;
    }
    
    # Summation (This is the portion that usually fails, requiring the defensive initialization block in the BEGIN section)
    for (i = 0; i < order_count; i++) {
        r = read_order[i];
        printf "%s", r;

        for (l in loci_arr) {
            L = loci_arr[l];
            base = (r in loci_base[L]) ? loci_base[L][r] : ".";
            ref = (L in ref_base) ? ref_base[L] : ".";
            printf "\t%s\t%s", base, ref;

            # "+0" as a trick to force a default of zero if the entry is missing!
            # Else, in case they are undefined!
            ab = loci_Abelow[L][r]+0; sum_Abelow[L] += ab;
            tb = loci_Tbelow[L][r]+0; sum_Tbelow[L] += tb;
            gb = loci_Gbelow[L][r]+0; sum_Gbelow[L] += gb;
            cb = loci_Cbelow[L][r]+0; sum_Cbelow[L] += cb;

            ae = loci_Aeq[L][r]+0; sum_Aeq[L] += ae;
            te = loci_Teq[L][r]+0; sum_Teq[L] += te;
            ge = loci_Geq[L][r]+0; sum_Geq[L] += ge;
            ce = loci_Ceq[L][r]+0; sum_Ceq[L] += ce;

            printf "\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d", ab, tb, gb, cb, ae, te, ge, ce;
        }
        print "";
    }

    printf "Sum";
    for (l in loci_arr) {
        L = loci_arr[l];
        ref = (L in ref_base) ? ref_base[L] : ".";
        printf "\t.\t%s", ref;
        printf "\t%d\t%d\t%d\t%d", sum_Abelow[L], sum_Tbelow[L], sum_Gbelow[L], sum_Cbelow[L];
        printf "\t%d\t%d\t%d\t%d", sum_Aeq[L], sum_Teq[L], sum_Geq[L], sum_Ceq[L];
    }
    print "";

    # Write summary file
    if (SUMMARY_FILE != "") {
        print "Locus\tRefBase\tA_belowQ\tT_belowQ\tG_belowQ\tC_belowQ\tA_eqAboveQ\tT_eqAboveQ\tG_eqAboveQ\tC_eqAboveQ" > SUMMARY_FILE;
        for (l in loci_arr) {
            L = loci_arr[l];
            ref = (L in ref_base) ? ref_base[L] : ".";
            printf "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n", L, ref, \
                sum_Abelow[L], sum_Tbelow[L], sum_Gbelow[L], sum_Cbelow[L], \
                sum_Aeq[L], sum_Teq[L], sum_Geq[L], sum_Ceq[L] >> SUMMARY_FILE;
        }
    }
}
' > "$OUTPUT_FILE"

echo "✅ Done. Detailed results: $OUTPUT_FILE"
echo "🧾 Summary saved to: $SUMMARY_FILE"

