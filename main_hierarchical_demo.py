"""Interactive demo for main_hierarchical.py: parse PDFs, then run single-study and batch extraction.

"""

from __future__ import annotations

import json
from pathlib import Path

from deet.main_hierarchical import (
    run_parse_pdfs,
    run_predict_batch,
    run_predict_single_study,
    setup_console_logging,
)

setup_console_logging()

######################################################PDF parsing (optional)
#input_folder = "misc/hierarchical_mvp/input/CarbonPricing"
# input_folder = "misc/hierarchical_mvp/input/galenos/pdf_selection"
# run_parse_pdfs(input_folder)

###FOR CLI usage, activate the venv and run:
## python -m deet.main_hierarchical parse_pdfs "misc\hierarchical_mvp\input\batch_pdfs"

######################################################Single-study extraction
# single_study_config = {
#     "study_type": "RCT",
#     "llm_model": "gpt-5.6-luna",
#     "max_tokens": 60000,
#     "dspy_cache": False,
#     "input_paths": ["C:\\Users\\qtnzls7\\OneDrive - University College London\\Downloads\\highqual_GALENOS_merged\\highqual_GALENOS_merged\\92256200.md"],
#     "output_parent_dir": "C:\\Users\\qtnzls7\\OneDrive - University College London\\Downloads",
#     "export_csv": False,
#     "export_xlsx": True,
#     "export_json": False,
# }

# single_study_config_path = Path("C:\\Users\\qtnzls7\\OneDrive - University College London\\Downloads\\demo_single_config.json")
# single_study_config_path.write_text(
#     json.dumps(single_study_config, indent=2), encoding="utf-8"
# )

# run_predict_single_study(str(single_study_config_path))

###FOR CLI usage, activate the venv, make sure the config file is present, and run:
## python -m deet.main_hierarchical predict_single_study "misc\hierarchical_mvp\configs\demo_single_config.json"

# ########################################################Batch extraction
batch_config = {
    "study_type": "RCT",
    "llm_model": "gpt-5.6-luna",
    "max_tokens": 60000,
    "dspy_cache": False,
    "input_folder": "DEET_workshop\\RCT\\texts",
    "output_parent_dir": "DEET_workshop\\RCT\\output",
    "export_csv": False,
    "export_xlsx": True,
    "export_json": True,
}

batch_config_path = Path("DEET_workshop\\RCT\\demo_batch_config_sol.json")
batch_config_path.write_text(json.dumps(batch_config, indent=2), encoding="utf-8")

run_predict_batch(str(batch_config_path))
#"gpt-6.1-sol",

# batch_config = {
#     "study_type": "ProgrammeWithCaching",
#     "llm_model": "gpt-6.1-sol",
#     "max_tokens": 80000,
#     "dspy_cache": False,
#     "input_folder": "C:\\Users\\qtnzls7\\Documents\\unicef\\to_pred",
#     "output_parent_dir": "C:\\Users\\qtnzls7\\Documents\\unicef",
#     "classification_framework_path": "C:\\Users\\qtnzls7\\Documents\\data-extraction-evaluation-toolkit\\deet\\hierarchical_mvp\\unicef_outcome_indicators_v2.csv",
#     "export_csv": False,
#     "export_xlsx": True,
#     "export_json": False,
# }

# batch_config_path = Path("C:\\Users\\qtnzls7\\Documents\\unicef\\demo_batch_config.json")
# batch_config_path.write_text(json.dumps(batch_config, indent=2), encoding="utf-8")

# run_predict_batch(str(batch_config_path))

###FOR CLI usage, activate the venv, make sure the config file is present, and run:
## python -m deet.main_hierarchical predict_batch "misc\hierarchical_mvp\configs\demo_batch_config.json"