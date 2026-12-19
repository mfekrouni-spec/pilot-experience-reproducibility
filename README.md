# Pilot experience monitoring: supplementary materials

Companion materials for *Can fewer physiological and behavioral signals distinguish pilot experience during simulated flight?*

## Contents and scope

This package contains the 445-feature dictionary, aggregate results, supplementary figures, and analysis code. The Table 7 script reconstructs the displayed results from saved aggregates. Participant-level data, explicit fold assignments, and historical raw extractors are not distributed.

## Reconstruct Table 7

From the repository root, run the following command with Python 3.11:

    python -B reproduce.py table7 --out table7_check

This check reconstructs the displayed results from aggregate inputs. It does not refit the models or regenerate the feature workbook.

## Data and validation

The source recordings are available through [CogPilot v1.0.0 on PhysioNet](https://doi.org/10.13026/azwa-ge48), subject to its access and data-use requirements. The exact derived feature workbook is not distributed with this package.

The manuscript's original validation split was based on runs. Runs from the same participant could appear in training and testing. The associated performance estimates do not establish generalization to unseen pilots.

For 397 of the 445 features, all available comparable archived values agreed; 48 features had at least one discrepancy. This comparison does not establish independent reconstruction of the workbook from raw recordings.

## Analysis with authorized inputs

See [analysis instructions](ANALYSIS.md) and [supplementary methods](Supplementary_Methods.md).
