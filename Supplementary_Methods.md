# Supplementary methods: feature extraction, model evaluation and statistics

## S1. Analysis inputs and scope

The analysis used 445 features from each of 419 instrument approaches by 35 pilots. We classified pilots by recorded flight and simulator time. The 24 pilots with fewer than 1,000 hours contributed 287 approaches. The 11 pilots with at least 1,000 hours contributed 132. We excluded pilot identifiers, run number, flight condition, recorded hours and flight error from the predictors. All predictor values were finite. The median imputation step therefore replaced no values. Each training partition supplied the means and standard deviations for scaling.

The [feature dictionary](feature_dictionary.csv) lists the signal source, calculation and units for each predictor. The [formula reference](feature_extraction/feature_formula_reference.json) describes the underlying measures. The [technical verification record](validation/feature_audit_summary.json) accompanies the dictionary.

## S2. Signal processing and terminology

The [processing guide](preprocessing/README.md) gives the acquisition and processing rates, resampling methods, filters, wavelet settings and event definitions for each signal. The definitions below explain how to interpret the feature names in the analysis code.

- **EDA and PPG.** The EDA input is resistance in kΩ. The script uses it without conversion to conductance. The field `scr_mean_recovery_time` averages recovery sample indices. The PPG field `ppg_peak_amplitude_mean` contains the maximum cleaned amplitude. The interval field `ppg_peak_interval_mean` is in samples.
- **Eye measurements.** The gaze index uses the logarithm of the unnormalized power spectrum. It depends on spectral shape and total power. The peak saccade measure is a percentile of changes in direction per sample. Fixation duration uses the time scale of the event table. The separate eye-event and binocular pupil analyses use the sample criteria in Appendix 1, section A4.
- **Respiration.** The fields `inhalation_duration` and `exhalation_duration` summarize intervals between successive peaks and successive troughs, respectively. Tidal volume and minute ventilation are uncalibrated voltage proxies. The field `rmssd` is the root mean square of peak-index spacings.
- **Group membership.** Eye Tracking combines 40 ocular features with 11 simulator head-pose descriptors. Head Movement contains the other 26 pose descriptors. A selection frequency for Eye Tracking therefore describes the entire 51-feature branch. It cannot establish the performance of an eye tracker alone.
- **Accelerometry.** Wavelet suffixes 1 through 5 correspond to details D5 through D1 in PyWavelets output order. Frequency-band features sum relative power.

## S3. Validation, tuning and uncertainty

We evaluated XGBoost, random forest and support vector machines with a radial basis function separately. Each retained signal group supplied a calibrated probability. The classifier combined these probabilities using nonnegative weights that summed to one. We fitted preprocessing, model parameters, calibration, any principal component projections and signal selection within the training partitions. The code regenerates fold assignments from the authorized workbook and checks them against the saved assignment checksums.

The evaluation used three shuffled, stratified five-fold splits of complete approaches (seeds 20261012, 1013658937 and 1624235602) and five search seeds per split sequence. The extension used base seed 20261020. Each outer training set used four inner folds. Tuning and calibration used three folds. Each tuning search used eight trials. The PCA controls considered 70%, 80%, 90% and 95% retained variance and an uncompressed option. The joint search used a population of 32 over 20 generations. The classification threshold was 0.50.

For a given number of groups, the main loss-aware rule considered configurations within two percentage points of the best complete-input validation accuracy, measured as balanced accuracy (BA). It selected the configuration with the highest minimum validation BA over the 36 pairs of missing groups. At evaluation, missing branches received zero weight and the remaining weights were rescaled to sum to one. We averaged each scenario over 15 evaluations before taking the lowest paired-loss mean.

For the classification intervals, 10,000 paired bootstrap draws resampled whole pilots within each experience group. Each draw retained all runs from a sampled pilot and reselected the worst pair. Intervals are conditional on fitted predictions. Pilots could contribute different approaches to the training and test sets. The [grouped alternative](validation/grouped_alternative/) holds out whole pilots and is separate from the performance estimates in Tables 8 and 9.

## S4. Flight error and within-pilot responses

We averaged flight error within each pilot and condition. Each of the four conditions contributed equally to the overall pilot mean. We used two-sided Mann–Whitney tests with tie and continuity corrections, Holm adjustment across eight comparisons and 50,000 stratified pilot-bootstrap draws (seed 20261026). Flight error retained its original duration-normalized scale.

The exploratory physiological comparisons used one mean per pilot and condition. We examined group differences, changes across conditions and their interaction separately. The three focused measures used Holm adjustment across nine tests. The wider screen used Benjamini–Hochberg adjustment across 445 features for each question. Tables 5 and 6 identify the selected examples and give pointwise confidence intervals.

## S5. Software and analysis inputs

The [classification environment](requirements.txt) uses Python 3.11.2. The [flight-error environment](statistical_analysis/flight_error/requirements_recorded.txt) uses Python 3.12.14. These versions apply to analyses of the derived workbook. The original signal-processing scripts used version-dependent library defaults. The original releases of NeuroKit2, PyWavelets and PyTrack were not recorded.

NeuroKit2 function references cover [time-domain HRV](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/hrv/hrv_time.html), [frequency-domain HRV](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/hrv/hrv_frequency.html), [nonlinear HRV](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/hrv/hrv_nonlinear.html), [MFDFA](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/complexity/fractal_dfa.html) and [EDA peak detection](https://neuropsychology.github.io/NeuroKit/_modules/neurokit2/eda/eda_peaks.html).

The [analysis instructions](ANALYSIS.md) distinguish checks that use aggregate files from model fitting that requires the derived workbook. The public commands start from these inputs. They do not generate the workbook from the restricted recordings.
