"""Tests for processed_gold_standard_annotations module."""

import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest
from destiny_sdk.references import ReferenceFileInput
from loguru import logger

from deet.data_models.base import (
    AnnotationType,
    Attribute,
    AttributeType,
    CategoricalOption,
    GoldStandardAnnotation,
)
from deet.data_models.documents import (
    Document,
    DocumentIdentity,
    GoldStandardAnnotatedDocument,
)
from deet.data_models.eppi import (
    EppiAttribute,
    EppiAttributeSelectionType,
    EppiDocument,
    EppiGoldStandardAnnotatedDocument,
)
from deet.data_models.processed_gold_standard_annotations import (
    CustomPromptPopulationMethod,
    ProcessedAnnotationData,
    ProcessedAttributeData,
    ProcessedEppiAnnotationData,
)
from deet.exceptions import RunAbortingError
from deet.processors.eppi_annotation_converter import EppiAnnotationConverter


def test_processed_annotation_data_export_linkage_mapper_csv_basic():
    """Test basic export_linkage_mapper_csv functionality."""
    doc1 = Document(
        name="Test Document 1",
        citation={"title": "Test Title 1", "authors": ["Author 1"]},
        document_id=12345678,
    )
    doc1.document_identity = DocumentIdentity(
        document_id=12345678,
        external_id="EXT123",
        doi=None,
        first_author="Author 1",
        year="2023",
    )

    doc2 = Document(
        name="Test Document 2",
        citation={"title": "Test Title 2", "authors": ["Author 2"]},
        document_id=87654321,
    )
    doc2.document_identity = DocumentIdentity(
        document_id=87654321,
        external_id="EXT456",
        doi=None,
        first_author="Author 2",
        year="2023",
    )

    processed_data = ProcessedAnnotationData(
        attributes=[],
        documents=[doc1, doc2],
        annotations=[],
        annotated_documents=[],
        attribute_id_to_label={},
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        processed_data.export_linkage_mapper_csv(tmp_path)
        with tmp_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 2

        row1 = next(row for row in rows if row["document_id"] == "12345678")
        assert row1["external_id"] == "EXT123"
        assert row1["name"] == "Test Document 1"
        assert row1["file_path"] == ""

        row2 = next(row for row in rows if row["document_id"] == "87654321")
        assert row2["external_id"] == "EXT456"
        assert row2["name"] == "Test Document 2"
        assert row2["file_path"] == ""

    finally:
        tmp_path.unlink(missing_ok=True)


def test_processed_annotation_data_export_linkage_mapper_csv_no_document_identity():
    """Test export_linkage_mapper_csv when document identity is not set."""
    doc1 = Document(
        name="Test Document 1",
        citation={"title": "Test Title 1", "authors": ["Author 1"]},
        document_id=12345678,
    )

    processed_data = ProcessedAnnotationData(
        attributes=[],
        documents=[doc1],
        annotations=[],
        annotated_documents=[],
        attribute_id_to_label={},
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        processed_data.export_linkage_mapper_csv(tmp_path)
        with tmp_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 1

        row = rows[0]
        assert row["document_id"] == "12345678"
        assert row["name"] == "Test Document 1"
        assert row["file_path"] == ""

    finally:
        tmp_path.unlink(missing_ok=True)


def test_processed_annotation_data_export_linkage_mapper_csv_no_base_dir():
    """Test export_linkage_mapper_csv when no base directory is provided."""
    doc1 = Document(
        name="Test Document 1",
        citation={"title": "Test Title 1", "authors": ["Author 1"]},
        document_id=12345678,
    )
    doc1.document_identity = DocumentIdentity(
        document_id=12345678,
        external_id="EXT123",
        doi=None,
        first_author="Author 1",
        year="2023",
    )

    doc2 = Document(
        name="Test Document 2",
        citation={"title": "Test Title 2", "authors": ["Author 2"]},
        document_id=87654321,
    )
    doc2.document_identity = DocumentIdentity(
        document_id=87654321,
        external_id="EXT456",
        doi=None,
        first_author="Author 2",
        year="2023",
    )

    processed_data = ProcessedAnnotationData(
        attributes=[],
        documents=[doc1, doc2],
        annotations=[],
        annotated_documents=[],
        attribute_id_to_label={},
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        processed_data.export_linkage_mapper_csv(tmp_path)
        with tmp_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 2

        row1 = next(row for row in rows if row["document_id"] == "12345678")
        assert row1["external_id"] == "EXT123"
        assert row1["name"] == "Test Document 1"
        assert row1["file_path"] == ""

        row2 = next(row for row in rows if row["document_id"] == "87654321")
        assert row2["external_id"] == "EXT456"
        assert row2["name"] == "Test Document 2"
        assert row2["file_path"] == ""

    finally:
        tmp_path.unlink(missing_ok=True)


def test_processed_eppi_annotation_data_inheritance():
    """Test that ProcessedEppiAnnotationData inherits correctly."""
    attribute = EppiAttribute(
        attribute_id=1,
        attribute_label="Test Attribute",
        output_data_type=AttributeType.STRING,
        prompt="Test prompt",
        custom_prompt=None,
    )

    doc = EppiDocument(
        name="Test Document",
        citation={"title": "Test Title", "authors": ["Author"]},
        document_id=12345678,
    )
    doc.document_identity = DocumentIdentity(
        document_id=12345678,
        external_id="EXT123",
        doi=None,
        first_author="Author",
        year="2023",
    )

    annotated_doc = EppiGoldStandardAnnotatedDocument(
        document=doc,
        annotations=[],
    )

    processed_data = ProcessedEppiAnnotationData(
        attributes=[attribute],
        documents=[doc],
        annotations=[],
        annotated_documents=[annotated_doc],
        attribute_id_to_label={1: "Test Attribute"},
        raw_data=None,
    )

    assert processed_data.total_attributes == 1
    assert processed_data.total_documents == 1
    assert processed_data.total_annotations == 0
    assert processed_data.total_annotated_documents == 1

    assert hasattr(processed_data, "export_linkage_mapper_csv")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        processed_data.export_linkage_mapper_csv(tmp_path)
        with tmp_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        assert len(rows) == 1
        row = rows[0]
        assert row["document_id"] == "12345678"
        assert row["external_id"] == "EXT123"
        assert row["name"] == "Test Document"

    finally:
        tmp_path.unlink(missing_ok=True)


@pytest.fixture
def test_csv_file(tmp_path, processed_data):
    """Create a test CSV file with from processed_data."""
    csv_file = tmp_path / "prompts.csv"
    processed_data.export_attributes_csv_file(csv_file)
    return csv_file


@pytest.fixture
def amended_csv_file(test_csv_file: Path) -> Path:
    """Modify the CSV produced by test_csv_file by adding a prompt for each row."""
    rows = []

    with test_csv_file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for i, row in enumerate(rows):
        row["prompt"] = f"Test prompt {i + 1}"

    with test_csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return test_csv_file


@pytest.fixture
def attribute_data() -> ProcessedAttributeData[Attribute]:
    """Two string attributes, as a generic CSV import gives them."""
    return ProcessedAttributeData(
        attributes=[
            Attribute(
                attribute_id=1,
                attribute_label="Study design",
                output_data_type=AttributeType.STRING,
            ),
            Attribute(
                attribute_id=2,
                attribute_label="Sample size",
                output_data_type=AttributeType.STRING,
            ),
        ]
    )


_PROMPT_CSV_HEADER = "attribute_id,prompt,output_data_type,option,option_description"


def _write_prompt_csv(tmp_path: Path, *rows: str) -> Path:
    csv_path = tmp_path / "prompts.csv"
    csv_path.write_text("\n".join([_PROMPT_CSV_HEADER, *rows]) + "\n", encoding="utf-8")
    return csv_path


class TestPromptCsvImport:
    """Importing prompts and output data types from a prompt CSV file."""

    def test_import_prompts_csv_updates_output_data_type(
        self, sample_eppi_data: dict, tmp_path: Path
    ) -> None:
        """Test that populate_custom_prompts from CSV updates output_data_type."""
        converter = EppiAnnotationConverter()
        with patch(
            "pathlib.Path.open",
            mock_open(read_data=json.dumps(sample_eppi_data)),
        ):
            result = converter.process_annotation_file(tmp_path / "fake.json")

        # Should have attributes with default output_data_type=BOOL
        assert len(result.attributes) > 0
        first_attr = result.attributes[0]
        assert all(
            [attr.output_data_type == AttributeType.BOOL for attr in result.attributes]  # noqa: C419
        )

        # Create CSV with output_data_type=string for first attribute
        csv_path = tmp_path / "prompts.csv"
        csv_path.write_text(
            "attribute_id,prompt,output_data_type\n"
            f"{first_attr.attribute_id},Test prompt,string\n",
            encoding="utf-8",
        )

        result.populate_custom_prompts(
            method=CustomPromptPopulationMethod.FILE, filepath=csv_path
        )

        assert all(
            isinstance(ann.output_data, AttributeType.STRING.to_python_type())
            for ann in result.annotations
            if ann.attribute.attribute_id == first_attr.attribute_id
        )

        assert all(
            ann.output_data != ""
            for ann in result.annotations
            if ann.attribute.attribute_id == first_attr.attribute_id
        )

        assert first_attr.output_data_type == AttributeType.STRING
        assert result.raw_data is not None
        assert len(result.raw_data.code_sets[0].attributes["AttributesList"]) == 1  # type:ignore[index]

    # minimal tests for csv import
    def test_import_prompts_csv_file_comprehensive(
        self, amended_csv_file, processed_data
    ) -> None:
        """Test CSV import functionality."""
        processed_data._import_prompts_csv_file(amended_csv_file)

        assert len(processed_data.attributes) == 3

        assert processed_data.attributes[0].prompt == "Test prompt 1"
        assert processed_data.attributes[1].prompt == "Test prompt 2"
        assert processed_data.attributes[2].prompt == "Test prompt 3"

    def test_import_prompts_with_csv_missing_prompt(
        self, amended_csv_file, processed_data
    ) -> None:
        """Test csv with one row missing prompts."""
        attr4 = EppiAttribute(  # type:ignore[call-arg]
            attribute_id=4,
            output_data_type=AttributeType.BOOL,
            attribute_selection_type=EppiAttributeSelectionType.INTERVENTION,
            attribute_label="yes",
        )
        processed_data.attributes.append(attr4)

        attr4.write_to_csv(amended_csv_file)

        # note the added arg - this means we keep all original attributes
        processed_data._import_prompts_csv_file(
            amended_csv_file, retain_only_csv_attributes=True
        )
        assert len(processed_data.attributes) == 3

        assert processed_data.attributes[0].prompt == "Test prompt 1"
        assert processed_data.attributes[1].prompt == "Test prompt 2"
        assert processed_data.attributes[2].prompt == "Test prompt 3"

    def test_import_prompts_with_csv_missing_prompt_read_all_attributes(
        self, amended_csv_file, processed_data
    ) -> None:
        """Test csv with one row missing prompt and retain_only_csv_attributes=False."""
        attr4 = EppiAttribute(  # type:ignore[call-arg]
            attribute_id=4,
            output_data_type=AttributeType.BOOL,
            attribute_selection_type=EppiAttributeSelectionType.INTERVENTION,
            attribute_label="yes",
        )
        processed_data.attributes.append(attr4)

        attr4.write_to_csv(amended_csv_file)

        # note the added arg - this means we keep all original attributes
        processed_data._import_prompts_csv_file(
            amended_csv_file, retain_only_csv_attributes=False
        )
        assert len(processed_data.attributes) == 4

        assert processed_data.attributes[0].prompt == "Test prompt 1"
        assert processed_data.attributes[1].prompt == "Test prompt 2"
        assert processed_data.attributes[2].prompt == "Test prompt 3"
        # attr4's prompt was not updated because CSV had empty prompt for ID 4
        assert processed_data.attributes[3].prompt is None

    def test_import_prompts_csv_invalid_attribute_aborts_run(
        self, tmp_path, processed_data
    ) -> None:
        """A row that leaves its attribute invalid stops the run."""
        csv_path = tmp_path / "prompts.csv"
        csv_path.write_text(
            "attribute_id,prompt,output_data_type\n1,Test prompt,categorical\n",
            encoding="utf-8",
        )
        with pytest.raises(RunAbortingError, match="attribute 1"):
            processed_data._import_prompts_csv_file(csv_path)

    def test_import_prompts_csv_unreadable_type_falls_back_to_bool(
        self, tmp_path, processed_data
    ) -> None:
        """An unreadable type still becomes bool, and the prompt is kept."""
        processed_data.attributes[0].output_data_type = AttributeType.STRING
        csv_path = tmp_path / "prompts.csv"
        csv_path.write_text(
            "attribute_id,prompt,output_data_type\n1,Test prompt,strnig\n",
            encoding="utf-8",
        )
        processed_data._import_prompts_csv_file(csv_path)

        [attribute] = processed_data.attributes
        assert attribute.output_data_type == AttributeType.BOOL
        assert attribute.prompt == "Test prompt"

    def test_import_prompts_csv_reads_option_rows(
        self, tmp_path, attribute_data
    ) -> None:
        """Option rows added to an exported file become the attribute's options."""
        csv_path = tmp_path / "prompts.csv"
        attribute_data.export_attributes_csv_file(csv_path)
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        rows[0].update(
            output_data_type="categorical",
            option="RCT",
            option_description="Randomised controlled trial",
        )
        # Attribute 1's prompt is only on its second row, which comes after
        # attribute 2's row
        rows.append(
            {
                "attribute_id": "1",
                "prompt": "What was the study design?",
                "option": "Cohort",
            }
        )
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        attribute_data._import_prompts_csv_file(csv_path)

        [attribute] = attribute_data.attributes
        assert attribute.prompt == "What was the study design?"
        assert attribute.output_data_type == AttributeType.CATEGORICAL
        assert attribute.options == [
            CategoricalOption(value="RCT", description="Randomised controlled trial"),
            CategoricalOption(value="Cohort"),
        ]

    def test_import_prompts_csv_reads_exported_options(
        self, tmp_path, attribute_data
    ) -> None:
        """A categorical attribute's options survive being exported and read back."""
        options = [
            CategoricalOption(value="RCT", description="Randomised controlled trial"),
            CategoricalOption(value="Cohort"),
        ]
        exported = ProcessedAttributeData(
            attributes=[
                Attribute(
                    attribute_id=1,
                    attribute_label="Study design",
                    prompt="What was the study design?",
                    output_data_type=AttributeType.CATEGORICAL,
                    options=options,
                )
            ]
        )
        csv_path = tmp_path / "prompts.csv"
        exported.export_attributes_csv_file(csv_path)

        attribute_data._import_prompts_csv_file(csv_path)

        [attribute] = attribute_data.attributes
        assert attribute.output_data_type == AttributeType.CATEGORICAL
        assert attribute.options == options

    def test_import_prompts_csv_conflicting_prompts_abort_run(
        self, tmp_path, attribute_data
    ) -> None:
        """Two different prompts for one attribute stop the run."""
        csv_path = _write_prompt_csv(
            tmp_path, "1,Design?,categorical,RCT,", "1,Other?,,Cohort,"
        )
        with pytest.raises(RunAbortingError, match="different values for prompt"):
            attribute_data._import_prompts_csv_file(csv_path)

    def test_import_prompts_csv_ignores_option_rows_of_other_types(
        self, tmp_path, attribute_data
    ) -> None:
        """Option rows of a non-categorical attribute are dropped, with a warning."""
        csv_path = _write_prompt_csv(tmp_path, "1,Design?,string,RCT,", "1,,,Cohort,")
        messages: list[str] = []
        logger_id = logger.add(messages.append, level="WARNING")
        try:
            attribute_data._import_prompts_csv_file(csv_path)
        finally:
            logger.remove(logger_id)

        [attribute] = attribute_data.attributes
        assert attribute.output_data_type == AttributeType.STRING
        assert attribute.options is None
        assert any("option rows in the prompt file are ignored" in m for m in messages)

    def test_import_prompts_csv_description_without_option_aborts_run(
        self, tmp_path, attribute_data
    ) -> None:
        """An option_description on a row with no option stops the run."""
        csv_path = _write_prompt_csv(tmp_path, "1,Design?,categorical,,Randomised")
        with pytest.raises(RunAbortingError, match="option_description without an"):
            attribute_data._import_prompts_csv_file(csv_path)


def _annotation_data(*gold_values: str) -> ProcessedAnnotationData:
    """
    Gold data with one string attribute and one document per gold value.

    Like the generic CSV converter, annotations are only on the annotated
    documents.
    """
    attribute = Attribute(
        attribute_id=1,
        attribute_label="Study design",
        output_data_type=AttributeType.STRING,
    )
    documents = [
        Document(
            name=f"Document {i}",
            citation=ReferenceFileInput(),
            document_id=i,
        )
        for i in range(len(gold_values))
    ]
    return ProcessedAnnotationData(
        attributes=[attribute],
        documents=documents,
        annotations=[],
        annotated_documents=[
            GoldStandardAnnotatedDocument(
                document=document,
                annotations=[
                    GoldStandardAnnotation(
                        attribute=attribute,
                        raw_data=value,
                        annotation_type=AnnotationType.HUMAN,
                    )
                ],
            )
            for document, value in zip(documents, gold_values, strict=True)
        ],
        attribute_id_to_label={1: "Study design"},
    )


class TestCategoricalGoldValues:
    """Checking categorical gold values against their options."""

    def test_values_that_are_not_options_abort_run(self, tmp_path) -> None:
        """Every gold value that is not an option is listed, and the run stops."""
        data = _annotation_data("RCT", "rct", "", "Randomised trial", "rct")
        csv_path = _write_prompt_csv(
            tmp_path, "1,Design?,categorical,RCT,", "1,,,Cohort,"
        )

        with pytest.raises(RunAbortingError) as excinfo:
            data.populate_custom_prompts(
                method=CustomPromptPopulationMethod.FILE, filepath=csv_path
            )

        assert 'Study design (ID 1): "", "Randomised trial", "rct"' in str(
            excinfo.value
        )

    def test_eppi_values_are_checked_after_they_are_rederived(
        self, sample_eppi_data: dict, tmp_path: Path
    ) -> None:
        """EPPI info-box text is checked, not the ``True`` held before types are set."""
        with patch(
            "pathlib.Path.open",
            mock_open(read_data=json.dumps(sample_eppi_data)),
        ):
            result = EppiAnnotationConverter().process_annotation_file(
                tmp_path / "fake.json"
            )
        csv_path = _write_prompt_csv(
            tmp_path,
            "5730447,Which arm?,categorical,Dolor si amet...,",
            "5730447,,,Placebo,",
        )

        result.populate_custom_prompts(
            method=CustomPromptPopulationMethod.FILE, filepath=csv_path
        )

        [annotation] = [
            ann for ann in result.annotations if ann.attribute.attribute_id == 5730447
        ]
        assert annotation.output_data == "Dolor si amet..."
