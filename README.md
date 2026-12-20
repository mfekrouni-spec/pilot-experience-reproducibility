# Signal selection for pilot monitoring in simulated flight

Companion materials for *Signal selection for pilot monitoring in simulated flight: Predictive accuracy, resilience to signal loss and within-pilot responsiveness*.

The study asks which signals distinguish pilots by recorded experience, how performance changes when two signals are unavailable, and which measurements vary within a pilot as flight conditions change. The analysis covers 419 simulated instrument approaches by 35 pilots. A signal group can share a device with another group.

## File guide

| File | Contents |
| --- | --- |
| [`README.md`](README.md) | Study overview and quick start for checking Table 9 |
| [`ANALYSIS.md`](ANALYSIS.md) | Aggregate checks and instructions for analyses with authorized inputs |
| [`Supplementary_Methods.md`](Supplementary_Methods.md) | Feature definitions, model evaluation and statistical methods |
| [`preprocessing/README.md`](preprocessing/README.md) | Sampling rates, filters and feature extraction methods by signal |
| [`feature_dictionary.csv`](feature_dictionary.csv) | Definitions, units and sources for all 445 features |
| [`feature_extraction/feature_formula_reference.json`](feature_extraction/feature_formula_reference.json) | Machine-readable formulas and feature definitions |
| [`validation/feature_audit_summary.json`](validation/feature_audit_summary.json) | Aggregate numerical checks on the archived features |
| [`reproduce.py`](reproduce.py) | Run the current Table 9 check or reproduce the legacy Table 7 results |
| [`results/figures/README.md`](results/figures/README.md) | Map manuscript figures to the existing plots |
| [`results/tables/Table_1.csv`](results/tables/Table_1.csv) | Signal groups and feature counts |
| [`results/tables/Table_2.csv`](results/tables/Table_2.csv) | Flight-error comparisons by experience group |
| [`results/tables/Table_3.csv`](results/tables/Table_3.csv) | Differences from the learned nine-group references |
| [`results/tables/Table_4.csv`](results/tables/Table_4.csv) | Feature counts, model sizes and prediction times |
| [`results/tables/Table_5.csv`](results/tables/Table_5.csv) | Physiological and behavioral measures by experience group |
| [`results/tables/Table_6.csv`](results/tables/Table_6.csv) | Within-pilot changes across flight conditions |
| [`results/tables/Table_7.csv`](results/tables/Table_7.csv) | Classifier tuning ranges and fixed settings |
| [`results/tables/Table_8.csv`](results/tables/Table_8.csv) | Classification performance for the nine-group controls |
| [`results/tables/Table_9.csv`](results/tables/Table_9.csv) | Balanced accuracy and 95% intervals by group count and selection rule |
| [`results/tables/Table_10.csv`](results/tables/Table_10.csv) | Sensitivity to the accuracy allowance used for signal selection |
| [`results/tables/Table_captions_and_notes.md`](results/tables/Table_captions_and_notes.md) | Manuscript table captions and interpretation notes |
| [`results/tables/table_captions.json`](results/tables/table_captions.json) | Machine-readable captions, headers and notes |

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
