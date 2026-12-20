# Reproduction and analysis instructions

Run each command from the repository root. Choose a new output directory for each table check.

## Table 9 from public aggregate data

```sh
python -B reproduce.py table9 --out table9_check
```

The command uses saved results for three classifiers, four group counts and two selection rules. For each combination it checks the mean complete-input balanced accuracy (BA) across 15 evaluations and the lowest of 36 paired-loss means. It reads the 95% limits from [the interval summary](results/classification_aggregates/performance_cluster_intervals.csv) and compares the formatted cells with [Table 9](results/tables/Table_9.csv). The command uses the existing bootstrap limits. It does not perform a new bootstrap.

The earlier command still produces the full set of archived point estimates, including complete-input ROC AUC.

```sh
python -B reproduce.py table7 --out archived_metrics
```

The folder name `statistical_analysis/table7` refers to the earlier numbering. The current [Table 7](results/tables/Table_7.csv) contains the tuning ranges. The table check requires only Python 3.11 and the public repository.

## Analyses with authorized inputs

The commands below require the derived feature workbook used in the study. The [CogPilot source recordings](https://doi.org/10.13026/azwa-ge48) and the derived workbook have different formats. Keep the workbook and any participant-level outputs outside public version control. The paths `private_inputs` and `run_outputs` illustrate local directories.

## Classification

Use Python 3.11.2 in an isolated environment and install the recorded dependencies with python -m pip install -r requirements.txt. The main analysis assigns runs to folds. The separate grouped analysis holds out entire pilots.

    python -B classification/expertise_1000h_pareto_pca_late_fusion/pilot_expertise_pareto_pca_late_fusion.py check --source private_inputs/features.xlsx
    python -B classification/expertise_1000h_pareto_pca_late_fusion/pilot_expertise_pareto_pca_late_fusion.py train --source private_inputs/features.xlsx --output run_outputs/reference
    python -B classification/expertise_1000h_late_fusion_sensor_ablation/pilot_expertise_sensor_ablation.py run --parent run_outputs/reference --output run_outputs/ablation
    python -B classification/expertise_1000h_reviewer_revision/pilot_expertise_revision.py run --parent run_outputs/reference --ablation run_outputs/ablation --output run_outputs/revision --outer-repeats 3 --search-seeds 5 --bootstrap 10000 --seed 20261020

The check command verifies the workbook, schema, and regenerated outer and inner folds without fitting models. Use a new output directory when switching source versions because the checkpoint fingerprints depend on the code.

ROC AUC and average precision are reported for complete-input conditions only. Masked-condition comparisons are based on the reported thresholded metrics and probability losses.

## Participant-disjoint comparison

    python -B validation/grouped_alternative/pilot_expertise_fivefold.py check --input private_inputs/features.xlsx --output run_outputs/grouped_check
    python -B validation/grouped_alternative/pilot_expertise_fivefold.py train --input private_inputs/features.xlsx --output run_outputs/grouped --no-final

## Exploratory flight-error analysis

Use the separate Python 3.12.14 environment documented in statistical_analysis/flight_error/requirements_recorded.txt.

    python -B statistical_analysis/flight_error/analyze_performance.py --input private_inputs/features.xlsx --out run_outputs/flight_error --draws 50000 --seed 20261026
    python -B results/plotting/plot_flight_error.py --source run_outputs/flight_error --out run_outputs/flight_error_figures
