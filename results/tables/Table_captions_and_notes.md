# Manuscript tables

The links follow the current manuscript numbering. BA means balanced accuracy. Full refers to complete inputs and loss refers to the lowest mean BA across the 36 paired losses. The CSV files retain the manuscript’s displayed precision. Cells with two lines in Tables 8 and 10 contain full and loss estimates in that order.

## [Table 1 Signal groups and original features](Table_1.csv)

ECG denotes electrocardiography, HRV heart rate variability, EDA electrodermal activity, PPG photoplethysmography and EMG electromyography. A signal group is a classifier branch. Multiple groups may share a device.

## [Table 2 Flight-error comparisons across all eight outcomes](Table_2.csv)

Means and differences are shown with marginal 95% bootstrap CIs. Group differences subtract the less experienced mean (n = 24) from the experienced mean (n = 11). Changes are computed within pilot. Adjusted p values refer to Holm-adjusted Mann–Whitney tests across eight outcomes. C1–C4 denote flight conditions.

## [Table 3 Paired differences from learned nine-group references](Table_3.csv)

Differences are balanced-accuracy percentage points (pp). Reduced configurations use loss-aware selection. Worst pair is the minimum across repeated mean scores for 36 paired-loss scenarios. Marginal whole-participant 95% intervals condition on fitted predictions. Approximate simultaneous bands across 273 contrasts were wider.

## [Table 4 Input requirements and computational resources](Table_4.csv)

Learned 9 denotes the nine-group reference without PCA. Reduced configurations use loss-aware selection. Feature counts are means across selected systems. Storage and times are medians across five benchmark folds, with seven timing repetitions per fold. MB = 1,000,000 bytes. Timing begins with precomputed features. Storage is serialized model size, not peak RAM.

## [Table 5 Physiological and behavioral measures by recorded flight experience](Table_5.csv)

Group differences compare 11 experienced with 24 less experienced pilots. RMSSD and torso SD are geometric means with relative differences in percent. All other entries are arithmetic means and differences in the stated units. CIs are pointwise. The first three rows use Holm adjustment across nine tests. The remaining rows illustrate the 445-feature screen with Benjamini–Hochberg adjustment for experience. RMS = root mean square amplitude. NN = interval between successive detected normal beats. Pupil values use the original eye summaries.

## [Table 6 Within-pilot changes from clear weather to restricted visibility with wind and turbulence](Table_6.csv)

All 35 pilots contributed to each mean. Changes are paired comparisons of condition 4 with condition 1, with pointwise CIs. Adjusted p values test variation across all four conditions. The first three rows use Holm adjustment and the others use Benjamini–Hochberg adjustment across 445 condition tests. Units and transformations follow Table 5. Online Resource 1 (sheets S1 and S5) gives means for all four conditions.

## [Table 7 Classifier tuning ranges](Table_7.csv)

All branches used balanced sample weights, eight tuning trials and three tuning folds. Log indicates logarithmic sampling. Preprocessing was refitted within tuning folds.

## [Table 8 Complete-input and worst paired-loss balanced accuracy for all controls](Table_8.csv)

Each cell reports complete-input BA on the first line and worst paired-loss BA on the second, in percent [95% CI]. All controls use nine groups. The first row is the main reference. Fixed PCA 95 retains 95% of within-group variance. The worst pair minimizes the mean score over 15 evaluations.

## [Table 9 Classification across group counts and selection rules](Table_9.csv)

Full denotes complete-input BA and loss denotes worst paired-loss BA, in percent [95% CI]. The nine-group rules returned the main reference at the two-point allowance. Intervals in Tables 8–10 use whole-pilot resampling within experience groups, conditional on the fitted predictions.

## [Table 10 Sensitivity to the complete-input accuracy allowance](Table_10.csv)

The CSV combines the three panels using a classifier column. Each cell gives the complete-input BA on the first line and worst paired-loss BA on the second, in percent [95% CI]. The main allowance was two percentage points (2 pp). All allowances use the same held-out runs and 36 pairs.

## Earlier numbering

The tuning ranges and controls moved from Tables 5 and 6 to Tables 7 and 8. The comparison formerly called Table 7 is now Table 9, with confidence intervals for complete-input and worst paired-loss BA. The additional complete-input ROC AUC values remain in the [archived score table](../../statistical_analysis/table7/table7_saved_metrics.csv). The [public check](../../ANALYSIS.md#table-9-from-public-aggregate-data) verifies Table 9 using the saved scores and intervals.
