"""Demo script: export EPPI gold data, build the reference mapping, and evaluate intervention extractions."""

from __future__ import annotations

import csv
from pathlib import Path

from deet.hierarchical_mvp.evaluate_hierarchical import (
    EvaluationMap,
    evaluate_fields,
    summarize_evaluation,
)
from deet.hierarchical_mvp.evaluation_helpers_hierarchical import (
    export_from_eppi,
    generate_reference_mapping_template,
)
#################################
json_path = Path("DEET_workshop\\RCT\\gold\\GALENOS_LSR1_58studies.json")#must exist and be an export from EPPI reviewer
gold_xlsx_path = Path("DEET_workshop\\RCT\\gold\\GALENOS_LSR1_eppi_export.xlsx")#this file will be created
mapping_csv_path = Path("DEET_workshop\\RCT\\gold\\reference_mapping_demo.csv")# will be created if it does not exist. if it does exist, it will be read
interventions_eval_csv_path = Path(
    "DEET_workshop\\RCT\\custom_output\\evaluation\\interventions_evaluation.csv"
)#this file will be created
outdir = Path("DEET_workshop\\RCT\\output")
llm_model = "gpt-5.6-luna"#your judge model

eval_map_dict: EvaluationMap = {
    "gold": {
        "sheet": "Arms",
        "column": "title",
    },
    "prediction": {
        "sheet": "interventions",
        "column": "group_name",
    },
    # Optional CSV-only context (does not change LLM matching):
    # "gold_context": ["reference_title", "Extraction_ID"],
    # "prediction_context": ["group_name", "Extraction_ID"],
    # Add equivalent secondary columns to help the LLM match ambiguous rows:
    # "support_columns": [
    #     {
    #         "gold_column": "reported_mean",
    #         "prediction_column": "group_summary_statistics",
    #     },
    #     {
    #         "gold_column": "reported_sd",
    #         "prediction_column": "group_sd",
    #     },
    # ],
}
##########################

# 1. Export the EPPI gold standard JSON into the Arms/Outcomes/Timepoints workbook.
export_from_eppi(json_path, gold_xlsx_path)
print(f"EPPI export written to {gold_xlsx_path}")

# 2. Generate the reference -> extraction-xlsx mapping template, if not already filled in.
if not mapping_csv_path.exists():
    generate_reference_mapping_template(gold_xlsx_path, mapping_csv_path)
    print(
        f"Mapping template written to {mapping_csv_path}. The script will now "
        f"match available files in {outdir}; add paths manually only for "
        "references without an automatic match."
    )


def guess_eppi_mapping(mapping_csv_path: Path, output_parent_dir: Path) -> None:
    """Find matching XLSX extraction files and update the mapping CSV."""
    with mapping_csv_path.open(newline="", encoding="utf-8-sig") as mapping_file:
        reader = csv.DictReader(mapping_file)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(f"Mapping CSV has no header: {mapping_csv_path}")
        rows = list(reader)

    if "extraction_xlsx_path" not in fieldnames:
        fieldnames.append("extraction_xlsx_path")

    files_by_reference_id: dict[str, list[Path]] = {}
    for file_path in output_parent_dir.rglob("study_*.xlsx"):
        filename_parts = file_path.stem.split("_", maxsplit=2)
        if len(filename_parts) >= 2 and filename_parts[0].casefold() == "study":
            files_by_reference_id.setdefault(filename_parts[1], []).append(file_path)

    matched_count = 0
    for row in rows:
        reference_item_id = row.get("reference_item_id")
        if reference_item_id is None or not reference_item_id.strip():
            continue

        matching_files = files_by_reference_id.get(reference_item_id.strip(), [])

        if len(matching_files) == 1:
            row["extraction_xlsx_path"] = str(matching_files[0].resolve())
            matched_count += 1
            print(f"Matching XLSX file found for {reference_item_id}: {matching_files[0].name}")
        elif len(matching_files) > 1:
            print(f"Multiple matching XLSX files found for {reference_item_id} in {output_parent_dir}. Please choose one manually or ensure only one file exists.")
            for file_path in matching_files:
                print(f"  - {file_path.name}")

    with mapping_csv_path.open("w", newline="", encoding="utf-8") as mapping_file:
        writer = csv.DictWriter(mapping_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Scanned {output_parent_dir.resolve()} and matched "
        f"{matched_count} reference(s) to extraction workbooks."
    )
    print(f"Updated mapping saved to {mapping_csv_path}")


# 3. Evaluate the configured fields via LLM-as-judge matching.
guess_eppi_mapping(mapping_csv_path, outdir)
evaluate_fields(
    mapping_csv_path,
    gold_xlsx_path,
    interventions_eval_csv_path,
    eval_map_dict,
    llm_model=llm_model,
)
print(f"Interventions evaluation written to {interventions_eval_csv_path}")

# 4. Print summary scores.
scores = summarize_evaluation(interventions_eval_csv_path)
print(
    f"TP={scores['TP']} FP={scores['FP']} FN={scores['FN']} TN={scores['TN']} | "
    f"precision={scores['precision']:.3f} recall={scores['recall']:.3f} f1={scores['f1']:.3f}"
)
