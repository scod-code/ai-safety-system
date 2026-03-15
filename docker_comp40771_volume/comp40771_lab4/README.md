# comp40771_lab4
## About Dataset
### Introduction

The database contains EEG recordings of subjects before and during the performance of mental arithmetic tasks.
Method of Recording Signals

The EEGs were recorded monopolarly using Neurocom EEG 23-channel system (Ukraine, XAI-MEDICA). The silver/silver chloride electrodes were placed on the scalp according to the International 10/20 scheme. All electrodes were referenced to the interconnected ear reference electrodes.
A high-pass filter with a 30 Hz cut-off frequency and a power line notch filter (50 Hz) were used. All recordings are artifact-free EEG segments of 60 seconds duration. At the stage of data preprocessing, the Independent Component Analysis (ICA) was used to eliminate the artifacts (eyes, muscle, and cardiac overlapping of the cardiac pulsation). The arithmetic task was the serial subtraction of two numbers. Each trial started with the communication orally 4-digit (minuend) and 2-digit (subtrahend) numbers (e.g. 3141 and 42).
Data Description

The data contains 36 csv files for each subject having 19 channels. It is converted from EDF to csv from the original data source.
The channels selected are Fp1, Fp2, F3, F4, F7, F8, T3,T4, C3, C4, T5, T6, P3, P4, O1, O2, Fz, Cz, Pz. These are the columns in the dataset.
Acknowledgements

### The data is taken from the following resources
https://www.mdpi.com/2306-5729/4/1/14
Goldberger, A., et al. "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation [Online]. 101 (23), pp. e215–e220." (2000).

## References
[1] Available online, [https://www.kaggle.com/datasets/amananandrai/complete-eeg-dataset/data](https://www.kaggle.com/datasets/amananandrai/complete-eeg-dataset/data), last accessed: 29/01/2026
