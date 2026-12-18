"""Data models for procesed annotation data."""

import csv
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from loguru import logger
from pydantic import BaseModel, ValidationError

from deet.data_models.base import (
    DEFAULT_ATTRIBUTE_TYPE,
    AnnotationType,
    Attribute,
    AttributeType,
    CategoricalOption,
    GoldStandardAnnotation,
)
from deet.data_models.documents import (
    Document,
    GoldStandardAnnotatedDocument,
)
from deet.data_models.enums import CustomPromptPopulationMethod
from deet.data_models.eppi import (
    EppiAttribute,
    EppiDocument,
    EppiGoldStandardAnnotatedDocument,
    EppiGoldStandardAnnotation,
    EppiRawData,
)
from deet.exceptions import RunAbortingError
from deet.extractors.base_extractor import DataExtractionConfig
from deet.processors.linker import DocumentReferenceLinker


class ProcessedAttributeData[AttributeT: Attribute](BaseModel):
    """
    Structured result from annotation processing.

    Contains only attributes, so the ProcessedAnnotationData class can
    subclass this
    """

    attributes: list[AttributeT]

    def _custom_prompts_cli(self) -> None:
        """
        Use an interactive CLI to have the user enter custom prompts.

        Args:
            attribute (Attribute): a single (Eppi)Attribute

        """
        for attribute in self.attributes:
            attribute.enter_custom_prompt()

    def export_attributes_csv_file(self, filepath: Path) -> None:
        """
        Write a csv file containing all attributes for prompt population.

        Args:
            filepath (Path): outfile path.


        """
        if filepath.suffix != ".csv":
            bad_filetype = "file ending must be .csv"
            raise ValueError(bad_filetype)
        filepath.unlink(missing_ok=True)
        for attribute in self.attributes:
            attribute.write_to_csv(filepath=filepath)

        logger.info(f"wrote attributes to file {filepath}.")

    @staticmethod
    def _validate_csv_file(filepath: Path) -> None:
        """Validate csv file exists and has correct extension."""
        if not filepath.exists():
            no_file = f"CSV file not found: {filepath}"
            raise FileNotFoundError(no_file)

        if filepath.suffix != ".csv":
            bad_suffix = "File must have .csv extension"
            raise ValueError(bad_suffix)

    @staticmethod
    def _validate_csv_headers(fieldnames: Sequence[str] | None) -> None:
        """Validate csv has required headers."""
        if fieldnames is None:
            empty_csv = "csv file is empty or has no headers"
            raise ValueError(empty_csv)

        required_fields = ["attribute_id", "prompt"]
        for field in required_fields:
            if field not in fieldnames:
                csv_missing_fields = (
                    f"csv must contain '{field}' column. "
                    f"Found columns: {', '.join(fieldnames)}"
                )
                raise ValueError(csv_missing_fields)

    @staticmethod
    def _group_csv_rows_by_attribute(
        rows: Iterable[dict[str, Any]],
    ) -> dict[int, list[dict[str, Any]]]:
        """
        Group prompt csv rows by attribute id, in order of first appearance.

        An attribute's rows need not be adjacent. Rows whose ``attribute_id``
        is missing or not an integer are skipped with a warning.
        """
        rows_by_attribute: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            try:
                attribute_id = int(row["attribute_id"])
            except (TypeError, ValueError):
                logger.warning(
                    f"Skipping row with invalid attribute_id: {row['attribute_id']!r}"
                )
                continue
            rows_by_attribute.setdefault(attribute_id, []).append(row)
        return rows_by_attribute

    def _apply_csv_rows(
        self,
        attribute_id: int,
        rows: list[dict[str, Any]],
        csv_attribute_ids_with_prompts: set[int],
        *,
        overwrite: bool = True,
    ) -> bool:
        """
        Update the matching attribute from its rows in the prompt csv.

        The prompt and output data type are given once per attribute, on any of
        its rows. Each row with an ``option`` adds an option of a categorical
        attribute.

        Returns
            bool: True if the rows were applied successfully, False otherwise

        """
        prompt = self._single_csv_value(rows, "prompt", attribute_id)
        if prompt is None:
            logger.debug(
                "prompt field is empty, "
                f"so we don't want this attribute {attribute_id}."
            )
            return False

        # Track attribute IDs that have non-empty prompts
        csv_attribute_ids_with_prompts.add(attribute_id)

        matching_attribute = None
        for attribute in self.attributes:
            if attribute.attribute_id == attribute_id:
                matching_attribute = attribute
                break

        if matching_attribute is None:
            logger.warning(
                f"No attribute found with ID {attribute_id}, skipping its rows"
            )
            return False

        # Update attribute with prompt, data type and options
        matching_attribute.populate_prompt_from_dict(
            {"attribute_id": attribute_id, "prompt": prompt}, overwrite=overwrite
        )

        try:
            csv_attr_type = AttributeType(
                self._single_csv_value(rows, "output_data_type", attribute_id)  # type:ignore[arg-type]
            )
        except ValueError as e:
            logger.error(
                f"Error processing row for attribute {attribute_id}: {e}. "
                "Setting attribute type to bool."
            )
            csv_attr_type = DEFAULT_ATTRIBUTE_TYPE
            processed = False
        else:
            processed = True

        options = self._csv_options(rows, attribute_id)
        if options and csv_attr_type != AttributeType.CATEGORICAL:
            logger.warning(
                f"Attribute {attribute_id} is {csv_attr_type}, so its option rows"
                " in the prompt file are ignored"
            )
            options = None

        matching_attribute.output_data_type = csv_attr_type
        matching_attribute.options = options
        try:
            matching_attribute.revalidate()
        except ValidationError as e:
            details = "; ".join(error["msg"] for error in e.errors())
            msg = (
                f"The prompt file rows for attribute {attribute_id} give an "
                f"invalid attribute: {details}"
            )
            raise RunAbortingError(msg) from e
        return processed

    @staticmethod
    def _single_csv_value(
        rows: list[dict[str, Any]], column: str, attribute_id: int
    ) -> str | None:
        """
        Return the one non-blank value a column has across an attribute's rows.

        A blank cell means "the same as this attribute's other rows", so a value
        may be given once or repeated, but rows that disagree are an error.

        Raises:
            RunAbortingError: If the attribute's rows give different values.

        """
        values = list(
            dict.fromkeys(
                value.strip()
                for row in rows
                if (value := row.get(column)) and value.strip()
            )
        )
        if len(values) > 1:
            msg = (
                f"The prompt file gives attribute {attribute_id} different values"
                f" for {column}: {values}. Give it once, or the same value on every"
                " row."
            )
            raise RunAbortingError(msg)
        return values[0] if values else None

    @staticmethod
    def _csv_options(
        rows: list[dict[str, Any]], attribute_id: int
    ) -> list[CategoricalOption] | None:
        """
        Collect the options given by an attribute's rows in the prompt csv.

        Returns:
            One option per row with an ``option`` value, or None if no row has one.

        Raises:
            RunAbortingError: If a row has an ``option_description`` but no
                ``option``.

        """
        options = []
        for row in rows:
            value = (row.get("option") or "").strip()
            description = (row.get("option_description") or "").strip()
            if not value:
                if description:
                    msg = (
                        f"The prompt file has an option_description without an"
                        f" option for attribute {attribute_id}: {description!r}"
                    )
                    raise RunAbortingError(msg)
                continue
            options.append(
                CategoricalOption(value=value, description=description or None)
            )
        return options or None

    def _filter_attributes_by_csv(
        self,
        csv_attribute_ids_with_prompts: set[int],
        *,
        retain_only_csv_attributes: bool = True,
    ) -> None:
        """Filter attributes based on CSV content and retention policy."""
        if retain_only_csv_attributes:
            original_count = len(self.attributes)
            # Only keep attributes that are in CSV AND have non-empty prompts
            self.attributes = [
                attr
                for attr in self.attributes
                if attr.attribute_id in csv_attribute_ids_with_prompts
            ]
            logger.info(
                f"filtered attributes from {original_count} to {len(self.attributes)} "
                f"(retained only those in CSV with non-empty prompts)"
            )

    def _import_prompts_csv_file(
        self,
        filepath: Path,
        *,
        retain_only_csv_attributes: bool = True,
        overwrite: bool = True,
    ) -> None:
        """
        Import prompts from a csv file.

        Args:
            filepath (Path): attribute/prompt input file.
            retain_only_csv_attributes (bool, optional): if True, filter self.attributes
                to only include attributes with ids & a non-null prompt found in csv.
                Defaults to True.
            overwrite (bool, optional): Overwrite existing prompts. Defaults to True.

        """
        self._validate_csv_file(filepath)

        csv_attribute_ids_with_prompts: set[int] = set()
        attributes_processed = 0

        with filepath.open(mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is not None:
                reader.fieldnames = [
                    name.lstrip("\ufeff").strip() if name else name
                    for name in reader.fieldnames
                ]

            self._validate_csv_headers(reader.fieldnames)

            rows_by_attribute = self._group_csv_rows_by_attribute(reader)

        for attribute_id, rows in rows_by_attribute.items():
            if self._apply_csv_rows(
                attribute_id=attribute_id,
                rows=rows,
                csv_attribute_ids_with_prompts=csv_attribute_ids_with_prompts,
                overwrite=overwrite,
            ):
                attributes_processed += 1

        logger.info(f"Processed {attributes_processed} prompts from {filepath}")

        self._filter_attributes_by_csv(
            csv_attribute_ids_with_prompts=csv_attribute_ids_with_prompts,
            retain_only_csv_attributes=retain_only_csv_attributes,
        )

    def _populate_prompts_from_taxonomy(
        self, config: DataExtractionConfig | None
    ) -> None:
        """Populate prompts from a taxonomy."""
        from deet.data_models.taxonomy import load_schemes_from_ttl

        if not config:
            config_required = (
                "DataExtractionConfig Required for prompt population with taxonomy"
            )
            raise ValueError(config_required)
        if not config.vocabulary_path:
            no_vocab = "Config must provide a path to a vocabulary"
            raise ValueError(no_vocab)
        if not config.vocabulary_path.exists():
            vocab_path_invalid = (
                f"vocabulary path {config.vocabulary_path} doesn't exist"
            )
            raise ValueError(vocab_path_invalid)
        schemes = load_schemes_from_ttl(config.vocabulary_path)
        mapped_schemes = [
            scheme.map_concepts(
                mapping_file=config.vocabulary_mapping_path,
                attributes=self.attributes,
            )
            for scheme in schemes
        ]
        attributes = []
        for scheme in mapped_schemes:
            for concept in scheme.concepts.values():
                concept.attribute.prompt = concept.build_prompt(
                    config.vocab_prompt_locations
                )
                concept.attribute.output_data_type = AttributeType.BOOL
                if not concept.attribute.concept_id:
                    concept.attribute.concept_id = concept.identifier
                    concept.attribute.attribute_label = concept.pref_label
                concept.attribute.revalidate()
                attributes.append(concept.attribute)
        self.attributes = cast("list[AttributeT]", attributes)

    def populate_custom_prompts(
        self,
        method: CustomPromptPopulationMethod,
        filepath: Path | None = None,
        config: DataExtractionConfig | None = None,
        **kwargs,
    ) -> None:
        """
        Populate custom prompts.

        Args:
            method (CustomPromptPopulationMethod)
            filepath (Path | None): infile path.

        Raises:
            FileNotFoundError: if method is file and there's no filepath.

        """
        if method == "cli":
            self._custom_prompts_cli()
        elif method == "file":
            if filepath is None:
                missing_filepath = "please specify a filepath!"
                raise FileNotFoundError(missing_filepath)
            self._import_prompts_csv_file(filepath=filepath, **kwargs)
        elif method == CustomPromptPopulationMethod.TAXONOMY:
            self._populate_prompts_from_taxonomy(config=config)
        else:
            not_impl = f"method {method} is not implemented. use cli or file."
            raise NotImplementedError(not_impl)

    @property
    def total_attributes(self) -> int:
        """Total number of attributes processed."""
        return len(self.attributes)


class ProcessedAnnotationData[
    AttributeT: Attribute,
    DocumentType: Document,
    GoldStandardAnnotationType: GoldStandardAnnotation,
    GoldStandardAnnotatedDocumentType: GoldStandardAnnotatedDocument,
](ProcessedAttributeData[AttributeT]):
    """
    Structured result from annotation processing.

    This model provides a clean, validated structure for all processed
    annotation data with useful properties and methods.
    """

    documents: list[DocumentType]
    annotations: list[GoldStandardAnnotationType]
    annotated_documents: list[GoldStandardAnnotatedDocumentType]
    attribute_id_to_label: dict[int, str]

    @property
    def total_documents(self) -> int:
        """Total number of documents processed."""
        return len(self.documents)

    @property
    def total_annotations(self) -> int:
        """Total number of annotations processed."""
        return len(self.annotations)

    @property
    def total_annotated_documents(self) -> int:
        """Total number of documents with annotations."""
        return len(self.annotated_documents)

    @property
    def all_doc_ids(self) -> list[int]:
        """Return a list of document IDs present in the dataset."""
        return [
            doc.safe_identity.document_id
            for doc in self.documents
            if doc.safe_identity.document_id is not None
        ]

    def get_attributes_by_attribute_type(
        self, attribute_type: AttributeType
    ) -> list[AttributeT]:
        """Get all attributes of a specific type."""
        return [
            attr for attr in self.attributes if attr.output_data_type == attribute_type
        ]

    def get_documents_with_annotations(self) -> list[DocumentType]:
        """Get only documents that have annotations."""
        annotated_doc_ids = {
            doc.document.document_id for doc in self.annotated_documents
        }
        return [doc for doc in self.documents if doc.document_id in annotated_doc_ids]

    def get_annotations_by_annotation_type(
        self, annotation_type: AnnotationType
    ) -> list[GoldStandardAnnotationType]:
        """Get all annotations of a specific type (human/llm)."""
        return [
            ann for ann in self.annotations if ann.annotation_type == annotation_type
        ]

    def get_attribute_by_id(self, attribute_id: int) -> Attribute | None:
        """Get an attribute by its ID."""
        for attr in self.attributes:
            if attr.attribute_id == attribute_id:
                return attr
        return None

    def populate_custom_prompts(
        self,
        method: CustomPromptPopulationMethod,
        filepath: Path | None = None,
        config: DataExtractionConfig | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """
        Populate custom prompts, then check the gold values against the attributes.

        Populating prompts can change attribute types and options, so gold
        ``raw_data`` is updated first, then categorical gold values are checked.
        """
        super().populate_custom_prompts(
            method, filepath=filepath, config=config, **kwargs
        )
        self._update_raw_data_from_attributes()
        self._check_categorical_gold_values()

    def _update_raw_data_from_attributes(self) -> None:
        """
        Update gold ``raw_data`` after attribute types change.

        Gold ``raw_data`` doesn't depend on attribute types here, so this does
        nothing. Subclasses whose source data does override it.
        """

    def _check_categorical_gold_values(self) -> None:
        """
        Check that categorical gold values are among their attributes' options.

        Raises:
            RunAbortingError: If any gold value, blank ones included, is not one
                of its options.

        """
        unmatched: dict[tuple[int, str], set[str]] = {}
        gold_annotations = (
            ann for document in self.annotated_documents for ann in document.annotations
        )
        for ann in gold_annotations:
            attribute = ann.attribute
            if attribute.output_data_type != AttributeType.CATEGORICAL:
                continue
            value = ann.output_data
            if value not in attribute.option_values:
                key = (attribute.attribute_id, attribute.attribute_label)
                unmatched.setdefault(key, set()).add(str(value))

        if unmatched:
            details = []
            for (attribute_id, label), values in unmatched.items():
                quoted = ", ".join(f'"{value}"' for value in sorted(values))
                details.append(f"{label} (ID {attribute_id}): {quoted}")
            msg = (
                "Gold-standard values of categorical attributes must be one of"
                f" their options, but these are not: {'; '.join(details)}"
            )
            raise RunAbortingError(msg)

    def export_linkage_mapper_csv(
        self,
        file_path: Path,
        document_base_dir: Path | None = None,
        path_type: Literal["full", "relative", "file"] = "file",
    ) -> None:
        """
        Export a csv mapper to link document IDs and filenames.

        If document_base_dir is not None, then attempt to pre-populate this.
        """
        existing_ids: set[int] = set()
        for d in self.documents:
            if d.document_identity is None or d.document_identity.document_id is None:
                d.init_document_identity(existing_ids=existing_ids)
            if d.document_identity and d.document_identity.document_id is not None:
                existing_ids.add(d.document_identity.document_id)

        pre_fill: dict[int, Path] = {}
        if document_base_dir is not None:
            linker = DocumentReferenceLinker(
                references=self.documents,
                document_base_dir=document_base_dir,
            )
            # Use all available strategies including FILENAME_EXTERNAL_ID
            # for better coverage
            pre_fill = linker.guess_file_paths()
            logger.info(
                f"pre-filled {len(pre_fill)} file paths from {document_base_dir}"
            )

        with file_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["document_id", "external_id", "name", "file_path"]
            )
            writer.writeheader()
            for d in self.documents:
                if (
                    d.document_identity is None
                    or d.document_identity.document_id is None
                ):
                    d.init_document_identity()
                doc_id = d.document_identity.document_id  # type: ignore[union-attr]
                external_id = d.document_identity.external_id  # type: ignore[union-attr]
                if doc_id is None:
                    no_doc_identity_err = (
                        f"document_identity was not set for document {d}"
                    )
                    raise ValueError(no_doc_identity_err)

                file_path_result = pre_fill.get(doc_id)  # type:ignore[assignment]
                if isinstance(file_path_result, Path):
                    if path_type == "full":
                        file_path_result = file_path_result.absolute()
                    elif path_type == "relative":
                        pass
                    elif path_type == "file":
                        file_path_result = Path(file_path_result.name)
                    else:
                        bad_filepath_formatting_err = (
                            f"path_type {path_type} is "
                            "not permitted. use `full`, `relative`, `file`."
                        )
                        raise NotImplementedError(bad_filepath_formatting_err)

                writer.writerow(
                    {
                        "document_id": doc_id,
                        "external_id": external_id,
                        "name": d.name,
                        "file_path": file_path_result,
                    }
                )

    def filter_documents_by_ids(self, target_ids: Collection[int]) -> None:
        """Filter documents and annotated documents in-place to match target IDs."""
        initial_doc_count = len(self.documents)
        target_set = set(target_ids)
        self.documents = [
            doc for doc in self.documents if doc.safe_identity.document_id in target_set
        ]
        self.annotated_documents = [
            adoc
            for adoc in self.annotated_documents
            if adoc.document.safe_identity.document_id in target_set
        ]
        doc_count = len(self.documents)
        logger.info(f"Filtered from {initial_doc_count} to {doc_count}")


class ProcessedEppiAnnotationData(
    ProcessedAnnotationData[
        EppiAttribute,
        EppiDocument,
        EppiGoldStandardAnnotation,
        EppiGoldStandardAnnotatedDocument,
    ]
):
    """
    Structured result from EPPI annotation processing.

    This differs from Base ProcessedAnnotationData by specifying raw_data as an
    EppiRawData object
    """

    raw_data: EppiRawData | None = None

    def _update_raw_data_from_attributes(self) -> None:
        """
        Re-derive each gold ``raw_data`` from types and ``AdditionalText``.

        An EPPI ``Report.json`` (or similar) only carries EPPI-Reviewer field names;
        it does not set each attribute's ``output_data_type`` in DEET. Ingested
        attributes default to ``bool`` from the codeset. The custom prompt
        definition file (e.g. a CSV with ``output_data_type`` such as
        ``string`` or ``bool``) is the source of those types, not the JSON. After
        prompts and types are populated, we re-apply
        ``eppi_output_data_from_eppi_fields`` so ``raw_data`` matches
        ``AdditionalText`` and the updated type (e.g. ``"32"`` for a string count,
        not boolean ``True`` from initial ingest only).
        """
        # Import inside the method: ``eppi_annotation_converter`` already imports
        # ``ProcessedEppiAnnotationData`` from this module, so a top-level import
        # would risk a circular import.
        from deet.processors.eppi_annotation_converter import (
            eppi_output_data_from_eppi_fields,
        )

        for ann in self.annotations:
            ann.raw_data = eppi_output_data_from_eppi_fields(
                ann.attribute.output_data_type,
                additional_text=ann.additional_text or "",
            )
