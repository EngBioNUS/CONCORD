############################### Summary of Script functions ###############################
denoiser.sh : screens through all the requested loci relative to the reference file individually, and outputs the counts of all the A/T/G/Cs from the read at the loci below or equal-and-above the set threshold Q-score.


####################### To use the script 'denoiser_singleloci.sh' #######################
### To run the script:
Make sure the scripts are converted into an executable unix file to run them on the command line! Converting the scripts into a unix file may be done with e.g. 'dos2unix', which may be installed in Ubuntu with the following command (only needs to be done once): 

sudo apt install dos2unix

##To convert the scripts into an executable unix file, run the following 2 lines:

dos2unix ./denoiser.sh
chmod +x denoiser.sh

### The script takes in as variables:
1. ONE .fasta reference file
2. ONE .bam alignment file
3. ONE list of loci in numerals to look at, in space seperated string format, in increasing size, e.g."312 807 2058"
4. ONE qScore in numerals to filter out at the positions of interest (optional, default=0 [everything is kept])

### Also needed are:
1. ONE .dict dictionary file for the .fasta reference
2. ONE .bai alignment file for each of the .bam alignment files
ALL the above should all be present in the same directory

### Dependencies:
1. sam2tsv from jvarkit (Lindenbaum, Pierre (2015): JVarkit: java-based utilities for Bioinformatics. figshare. http://dx.doi.org/10.6084/m9.figshare.1425030)

### The script outputs:
1. ONE OUTPUT_FILE that contains all the details
2. ONE SUMMARY_FILE that summaries the results, for above_and_equal_qScore ONLY!

### Example:
To look at loci 312, 807 and 2058 individually, for qScore above 20, run the following line:

./denoiser.sh -R ./reference.fasta -A ./alignment.bam -L "312 807 2058" -Q 20


