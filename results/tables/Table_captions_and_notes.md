# Table captions and notes

Table 1 Signal groups and original features

ECG: electrocardiography; HRV: heart-rate variability; EDA: electrodermal activity; PPG: photoplethysmography; EMG: electromyography. A group is a prediction branch and need not correspond to a separate device.

Table 2 Flight-error comparisons across all eight outcomes

n = 24 less-experienced and 11 experienced participants throughout. Differences are experienced minus less experienced, on the recorded scale. Change outcomes subtract condition 1 within participant. Intervals describe mean differences and are marginal, without multiplicity adjustment. Two-sided Mann–Whitney p-values are Holm-adjusted across all eight comparisons. Tests and intervals address different summaries and error criteria.

Table 3 Paired differences from learned nine-group references

Differences are balanced-accuracy percentage points (pp). Reduced configurations use loss-aware selection. Worst pair is the minimum across repeated mean scores for 36 paired-loss scenarios. Marginal whole-participant 95% intervals condition on fitted predictions. Approximate simultaneous bands across 273 contrasts were wider and did not establish complete-input superiority for a reduced configuration.

Table 4 Input requirements and computational resources

Learned 9 denotes the nine-group reference without PCA; reduced configurations use loss-aware selection. Feature counts are means across selected systems. Storage and times are medians across five benchmark folds, with seven timing repetitions per fold. MB = 1,000,000 bytes. Timing begins with precomputed features. Storage is serialized model size, not peak RAM.

Table 5 Classifier tuning ranges

All branches used balanced sample weights, eight tuning trials and three tuning folds. Log indicates logarithmic sampling. Preprocessing was refitted within tuning folds.

Table 6 Complete-input and worst paired-loss balanced accuracy for all controls

Values are percentages averaged across 15 evaluations. Full: all inputs available. Loss: worst of 36 paired-loss scenarios after averaging within scenario. No PCA learned weights is the main reference. Fixed PCA 95 retains 95% of variance within each group. All controls require all nine signal groups.

Table 7 Classification across group counts and selection rules

Accuracy and loss-aware denote the two selection rules. BA and loss BA are percentages. AUC is complete-input ROC AUC on a 0–1 scale. Complete-input BA and AUC average 15 evaluations. Loss BA is the minimum of the 36 scenario-specific mean scores. Both nine-group rules reproduce the learned control without PCA. AUC is not reported for loss scenarios.
