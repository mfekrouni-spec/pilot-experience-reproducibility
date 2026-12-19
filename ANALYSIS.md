# Analysis instructions

Run commands from the repository root. The aggregate Table 7 check in the README does not require private inputs. The commands below require the exact archived feature workbook; it is not supplied here, and the source recordings are not a drop-in replacement. The paths under private_inputs and run_outputs are local examples. Do not distribute their contents.

## Classification

Use Python 3.11.2 in an isolated environment and install the recorded dependencies with python -m pip install -r requirements.txt. The original classification models use run-level outer splits; the separate grouped analysis holds out entire participants and does not reproduce the original manuscript scores.

    python -B classification/expertise_1000h_pareto_pca_late_fusion/pilot_expertise_pareto_pca_late_fusion.py check --source private_inputs/features.xlsx
    python -B classification/expertise_1000h_pareto_pca_late_fusion/pilot_expertise_pareto_pca_late_fusion.py train --source private_inputs/features.xlsx --output run_outputs/reference
    python -B classification/expertise_1000h_late_fusion_sensor_ablation/pilot_expertise_sensor_ablation.py run --parent run_outputs/reference --output run_outputs/ablation
    python -B classification/expertise_1000h_reviewer_revision/pilot_expertise_revision.py run --parent run_outputs/reference --ablation run_outputs/ablation --output run_outputs/revision --outer-repeats 3 --search-seeds 5 --bootstrap 10000 --seed 20261020

The check command verifies the workbook, schema, and regenerated outer and inner folds without fitting models. Generate fresh outputs with this source version: checkpoints produced by historical source files have different code fingerprints.

ROC AUC and average precision are reported for complete-input conditions only. Masked-condition comparisons are based on the reported thresholded metrics and probability losses.

## Participant-disjoint comparison

    python -B validation/grouped_alternative/pilot_expertise_fivefold.py check --input private_inputs/features.xlsx --output run_outputs/grouped_check
    python -B validation/grouped_alternative/pilot_expertise_fivefold.py train --input private_inputs/features.xlsx --output run_outputs/grouped --no-final

## Exploratory flight-error analysis

Use the separate Python 3.12.14 environment documented in statistical_analysis/flight_error/requirements_recorded.txt.

    python -B statistical_analysis/flight_error/analyze_performance.py --input private_inputs/features.xlsx --out run_outputs/flight_error --draws 50000 --seed 20261026
    python -B results/plotting/plot_flight_error.py --source run_outputs/flight_error --out run_outputs/flight_error_figures
