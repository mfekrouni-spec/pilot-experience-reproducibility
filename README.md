# Signal selection for pilot monitoring in simulated flight

Companion materials for *Signal selection for pilot monitoring in simulated flight: Predictive accuracy, resilience to signal loss and within-pilot responsiveness*.

The study asks which signals distinguish pilots by recorded experience, how performance changes when two signals are unavailable, and which measurements vary within a pilot as flight conditions change. The analysis covers 419 simulated instrument approaches by 35 pilots. A signal group can share a device with another group.

## Find a result

| Question | Files |
| --- | --- |
| What did each channel measure? | [Signal processing](preprocessing/README.md), [445-feature dictionary](feature_dictionary.csv) and [formula reference](feature_extraction/feature_formula_reference.json) |
| Which comparisons appear in the manuscript? | [Tables 1–10 with notes](results/tables/Table_captions_and_notes.md) and [figure guide](results/figures/README.md) |
| How were the models evaluated? | [Supplementary methods](Supplementary_Methods.md) and [analysis instructions](ANALYSIS.md) |
| Where are the classification estimates? | [Aggregate results](results/classification_aggregates/) and [Table 9](results/tables/Table_9.csv) |

## Check Table 9 without participant data

From the repository root, use Python 3.11 and a new output directory.

```sh
python -B reproduce.py table9 --out table9_check
```

This command checks the complete-input and worst paired-loss balanced accuracies against the saved scores. It reads the 95% confidence limits from the saved participant-bootstrap summary and compares all 48 entries with the distributed table. It writes `table9_check/Table_9.csv`. The check uses the Python standard library and requires no retraining.

The earlier `table7` command remains available for the archived results, including complete-input ROC AUC. In the current manuscript, [Table 7](results/tables/Table_7.csv) lists tuning ranges. The classification comparison appears in Table 9.

## Data access and interpretation

The [CogPilot recordings on PhysioNet, version 1.0.0](https://doi.org/10.13026/azwa-ge48) require registration and acceptance of the PhysioNet Restricted Health Data Use Agreement. The public files include aggregate results, feature definitions and analysis code. The derived feature workbook, participant records, fold assignments and original raw-signal extraction programs are excluded. Model fitting starts from the authorized feature workbook.

The main analysis tests additional approaches by pilots in the study. Separate runs by a pilot can appear in training and testing. The [participant-disjoint comparison](ANALYSIS.md#participant-disjoint-comparison) addresses a different question about previously unseen pilots.
