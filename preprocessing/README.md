# Signal preprocessing and feature extraction methods

This guide describes the sampling rates, filters, wavelet settings and event definitions used to extract features from each signal group.

The analysis used 445 features across nine signal groups. The [feature dictionary](../feature_dictionary.csv) gives the definition, unit and source of each column. The rates below describe the settings used by the extraction code. The [CogPilot data dictionary](https://physionet.org/content/virtual-reality-piloting/1.0.0/) describes device acquisition rates. These rates can differ.

## Cardiac and autonomic measurements

| Signal | Processing rate | Method and artifact handling |
| --- | --- | --- |
| ECG and heart rate variability | 128 Hz, with a 512 Hz branch for two pilots | The script cleans the first ECG projection with NeuroKit2 (`neurokit`), detects R-peaks and computes interval summaries. It skips recordings shorter than two seconds, failed recordings and files without peaks. Beat detection is automatic. |
| Electrodermal activity | 128 Hz processing parameter | The input is hand resistance (`eda_hand_l_kOhms`). The resampling condition tests column names. The script applies a db8 wavelet transform with periodization at the maximum depth chosen by PyWavelets. Index 7 selects the coefficient array for estimating noise. A hard universal threshold precedes NeuroKit2 cleaning and BioSPPy processing. Event averages retain the library’s handling of missing values. |
| Photoplethysmography | 128 Hz processing parameter | NeuroKit2 cleans the finger pulse signal in mV and extracts pulse and interval measures. The branch uses no separate rate conversion or motion mask. The device documentation also lists a 1,024 Hz acquisition setting. |

## Muscle activity and respiration

| Signal | Processing rate | Method and artifact handling |
| --- | --- | --- |
| Wrist EMG | 128 Hz, with a 512 Hz branch for two pilots | A fourth-order Butterworth filter passes 20–60 Hz at 128 Hz and 20–200 Hz at 512 Hz. The script applies forward and backward filtering, rectification and a fourth-order 6 Hz low-pass filter in both directions. A maximum-depth sym4 wavelet transform with soft universal thresholding denoises the envelope. Summaries cover the full run. The script skips empty files and uses no separate artifact mask. |
| Respitrace belt | 1,024 Hz to 128 Hz by FFT resampling | The script compares db4, sym5 and coif5 wavelets with periodization. It tests levels from 1 through the smaller of 5 and the maximum db4 level minus one. It uses soft universal thresholding and selects the highest reconstruction-to-residual signal-to-noise ratio. Wavelet descriptors use db4 at level 4. The script skips recordings with fewer than 1,024 samples and replaces missing values with zero. Peak spacing is at least floor(128 × 60 / 18) samples and prominence is at least half a signal standard deviation. |
| Shimmer chest respiration | 128 or 512 Hz to 128 Hz | Processing follows the belt procedure, including its minimum length and missing-value rules. The script also detects troughs and derives uncalibrated voltage proxies. |

## Motion and eye measurements

| Signal | Processing rate | Method and artifact handling |
| --- | --- | --- |
| Forearm acceleration | 128 Hz, with a 512 Hz branch for two pilots | For each axis and the vector magnitude, the code compares db4 level-5 soft thresholding, a five-sample moving average and Gaussian smoothing with a two-sample standard deviation. It selects the highest signal-to-noise ratio using the raw signal minus the filtered signal as the residual. Feature extraction uses db4 level 5 with symmetric boundaries. There is no additional gravity subtraction, artifact mask or resampling. |
| Torso acceleration | 128 Hz processing parameter | The same denoising candidates and descriptors apply to each torso axis and the vector magnitude. There is no separate gravity removal, artifact mask or resampling. |
| HTC Vive Pro Eye | 250 Hz nominal | The gaze index uses axis-wise Welch spectra. The script scales differences in day-based timestamps by 1,000. This expression does not convert days to seconds, so the index should be interpreted on its recorded scale. The script summarizes pupil diameter and eye openness. For the archived PyTrack event labels, the event conversion drops missing rows. Openness at or below 0.5 denotes closure. Event summaries use left-eye openness above 0.5 and omit the last two retained indices. The separate binocular sensitivity analysis applies its own validity criteria. |
| Simulator head pose | 4 Hz target | The script estimates the rate from positive timestamp gaps. It retains near-4 Hz sample counts and otherwise resamples by FFT. Before reducing the rate, it applies a fourth-order zero-phase Butterworth filter with a cutoff of min(1.8 Hz, 0.95 × native Nyquist frequency). It drops nonnumeric or missing rows and skips recordings with fewer than 50 rows. If resampling fails, the code uses the original samples and retains the 4 Hz feature parameter. It does not unwrap angles. |

For wavelet thresholding, the universal threshold is (MAD / 0.6745) × √(2 ln n). The implementation determines whether the numerator uses the median absolute coefficient magnitude or the median absolute deviation from the median.

The Eye Tracking branch contains 40 ocular measures and 11 measures of head pose. The remaining 26 head-pose measures form the Head Movement branch. See the [supplementary methods](../Supplementary_Methods.md) for feature terminology and software versions.
