#!/usr/bin/env bash
# Re-runs the topic-control revision (steps 1-3). Does not change the six original CSVs in results/topic_control/.
# Step 4 (blank annotation sheets) is not part of the normal workflow; run it separately if needed.
# Steps 5-7 need completed human annotations and are run separately.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
$PY src/topic_control/01_verify_and_diagnose.py
$PY src/topic_control/02_sensitivity_and_tables.py
$PY src/topic_control/03_figures.py
