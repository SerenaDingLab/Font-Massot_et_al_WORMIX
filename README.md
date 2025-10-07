Code for the Paper: Intrinsic strain-specific behaviour predicts emergent collective aggregation in heterogeneous C. elegans groups
Author: Narcís Font Massot
Date: October 2025

#----------

(Data will be available upon publication)
To run the code replace the directory (data_script_dir) in the scripts with the directory where you have stored the data.
The datadirectory list  is used further to load and identify each replicate that can be found in the data folder.

#----------


Folder Structure:

- DataAnalysis: Includes scripts to generate the figures for the paper
- Model: Includes model code (single run and batch processing)

#----------

Other remarks:
Since there is a fairly amount of overlap between the analysis of the different sections, different figure parts are plotted together.

During the analysis the notation of the strains compared to the paper is the following:

N2 = ATU4301
npr-1 = OMG2
CB4856 = SSD04

MIX 3 indicates heterogeneous experiments. (20+20 individuals)

#----------

Data directory list 1 contains filenames for MIX-1 Experiments and data_directory_list_2 contains filenames for MIX-2 Experiments

Libraries to run the code: See (and install) requirements.txt in a new virtual environment.