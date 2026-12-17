"""Convert annotation JSON files to Pydantic models."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeAlias, cast

from loguru import logger
from pydantic import TypeAdapter

from deet.data_models.base import SUPPORTED_TYPES, AnnotationType, AttributeType
from deet.data_models.enums import EppiGoldField
from deet.data_models.eppi import (
    EppiAttribute,
    EppiDocument,
    EppiGoldStandardAnnotatedDocument,
    EppiGoldStandardAnnotation,
    EppiItemAttributeFullTextDetails,
    EppiRawData,
)
from deet.data_models.processed_gold_standard_annotations import (
    ProcessedEppiAnnotationData,
)
from deet.exceptions import UnsupportedEppiAttributeTypeError
from deet.processors.base_converter import (
    DEFAULT_ANNOTATED_DOCUMENTS_FILENAME,
    DEFAULT_ATTRIBUTE_MAPPING_FILENAME,
    DEFAULT_ATTRIBUTES_FILENAME,
    DEFAULT_BASE_OUTPUT_DIR,
    DEFAULT_DOCUMENTS_FILENAME,
    AnnotationConverter,
    Outfiles,
)
from deet.utils.text_normalisation import normalize_string_for_match

# JSON-serializable values allowed in ``GoldStandardAnnotation.raw_data`` before
# coercion to ``output_data``. This mapper does not return ``None``; empty or
# invalid input uses :meth:`AttributeType.missing_annotation_default` per type.
# ``TypeAlias`` (not PEP 695 ``type``): pre-commit's mypy 1.14 hook misparses ``type``.
EppiRawDataValue: TypeAlias = bool | str | int | float | list[Any] | dict[str, Any]  # noqa: UP040


def _parse_eppi_integer(additional: str, output_data_type: AttributeType) -> int:
    """
    Parse stripped EPPI ``AdditionalText`` into an integer ``raw_data`` value.

    Args:
        additional: Stripped ``AdditionalText``.
        output_data_type: Must be :attr:`AttributeType.INTEGER` (used for defaults).

    Returns:
        Parsed integer or :meth:`AttributeType.missing_annotation_default` on empty
        or invalid input.

    """
    if not additional:
        return cast("int", output_data_type.missing_annotation_default())
    try:
        return int(float(additional))
    except ValueError:
        return cast("int", output_data_type.missing_annotation_default())


def _parse_eppi_float(additional: str, output_data_type: AttributeType) -> float:
    """
    Parse stripped EPPI ``AdditionalText`` into a float ``raw_data`` value.

    Args:
        additional: Stripped ``AdditionalText``.
        output_data_type: Must be :attr:`AttributeType.FLOAT` (used for defaults).

    Returns:
        Parsed float or :meth:`AttributeType.missing_annotation_default` on empty or
        invalid input.

    """
    if not additional:
        return cast("float", output_data_type.missing_annotation_default())
    try:
        return float(additional.replace(",", ""))
    except ValueError:
        return cast("float", output_data_type.missing_annotation_default())


def _parse_eppi_list_or_dict(
    additional: str,
    output_data_type: AttributeType,
) -> EppiRawDataValue:
    """
    Parse stripped EPPI ``AdditionalText`` JSON into list or dict ``raw_data``.

    Args:
        additional: Stripped ``AdditionalText`` (JSON string).
        output_data_type: :attr:`AttributeType.LIST` or :attr:`AttributeType.DICT`.

    Returns:
        Parsed collection or :meth:`AttributeType.missing_annotation_default` if empty,
        invalid JSON, or wrong Python type.

    """
    if not additional:
        return output_data_type.missing_annotation_default()
    try:
        parsed: Any = json.loads(additional)
    except (json.JSONDecodeError, TypeError):
        return output_data_type.missing_annotation_default()
    py_type = output_data_type.to_python_type()
    if isinstance(parsed, py_type):
        return cast("EppiRawDataValue", parsed)
    return output_data_type.missing_annotation_default()


def eppi_output_data_from_eppi_fields(
    output_data_type: AttributeType,
    *,
    additional_text: str,
) -> EppiRawDataValue:
    """
    Map EPPI evidence onto typed ``raw_data`` for coerced ``output_data``.

    **Glossary**

    - **Codes:** Rows under ``References[].Codes`` in EPPI export JSON. Each row
      means the reviewer applied that code for the reference (e.g. ticked a box).
    - **raw_data:** The value stored on ``GoldStandardAnnotation`` before / during
      coercion to the Python type implied by the attribute.
    - **output_data:** The coerced, typed value used in evaluation (derived from
      ``raw_data``). For EPPI ingest, booleans reflect **code presence**; other types
      come from the ``AdditionalText`` field.

    A Code row exists means the attribute was applied. For boolean attributes that is
    ``True`` even when ``AdditionalText`` is empty (the checkbox alone carries the
    positive annotation).

    For every non-boolean type, only the info-box ``AdditionalText`` is used.
    ``ItemAttributeFullTextDetails`` is not used for the stored value (it may still be
    attached to the model for other uses). Evaluation of string, integer, and
    float may score highlight spans instead via
    :func:`resolve_eppi_gold_candidates` without rewriting ``raw_data``.

    Args:
        output_data_type: Target attribute type (from codeset or prompt CSV).
        additional_text: EPPI ``AdditionalText`` / info-box value.

    Returns:
        Value to store in ``GoldStandardAnnotation.raw_data`` (then coerced via
        ``output_data``). Never ``None``; see module-level note on
        ``EppiRawDataValue``.

    """
    additional = (additional_text or "").strip()

    if output_data_type == AttributeType.BOOL:
        return True
    if output_data_type == AttributeType.STRING:
        return additional
    if output_data_type == AttributeType.INTEGER:
        return _parse_eppi_integer(additional, output_data_type)
    if output_data_type == AttributeType.FLOAT:
        return _parse_eppi_float(additional, output_data_type)
    if output_data_type in (AttributeType.LIST, AttributeType.DICT):
        return _parse_eppi_list_or_dict(additional, output_data_type)

    raise UnsupportedEppiAttributeTypeError(output_data_type)


# Sentinel: caller did not pass a stored ``output_data`` (distinct from a
# stored ``None`` produced by failed numeric coercion).
_STORED_OUTPUT_UNSET = object()

_SCALAR_GOLD_TYPES: frozenset[AttributeType] = frozenset(
    {
        AttributeType.STRING,
        AttributeType.INTEGER,
        AttributeType.FLOAT,
    }
)


def _successful_scalar_value(
    output_data_type: AttributeType,
    text: str,
) -> EppiRawDataValue | None:
    """
    Parse one info-box or highlight string into a scalar gold value.

    Empty text and numeric text that is not a single number return ``None``.
    A passage such as ``235 smokers`` is not a number. Integer parsing matches
    :func:`_parse_eppi_integer` (no thousands separator). Float parsing matches
    :func:`_parse_eppi_float` (commas removed).

    Args:
        output_data_type: String, integer, or float.
        text: Candidate text, not yet stripped.

    Returns:
        Parsed value, or ``None`` when this text is not a gold answer of
        ``output_data_type``.

    """
    stripped = text.strip()
    if not stripped or output_data_type == AttributeType.STRING:
        return stripped or None
    parsers = {
        AttributeType.INTEGER: lambda value: int(float(value)),
        AttributeType.FLOAT: lambda value: float(value.replace(",", "")),
    }
    parser = parsers.get(output_data_type)
    if parser is None:
        return None
    try:
        return parser(stripped)
    except ValueError:
        return None


def _dedupe_gold_candidates(
    values: Sequence[EppiRawDataValue],
    output_data_type: AttributeType,
) -> tuple[EppiRawDataValue, ...]:
    """
    Drop duplicate gold candidates, keeping the first spelling.

    String duplicates are compared with :func:`normalize_string_for_match`.
    Numbers are compared by value.

    Args:
        values: Parsed candidates in display order.
        output_data_type: Attribute type used to choose the comparison key.

    Returns:
        Unique candidates in first-seen order.

    """
    seen: set[object] = set()
    unique: list[EppiRawDataValue] = []
    for value in values:
        key: object
        if output_data_type == AttributeType.STRING:
            key = normalize_string_for_match(str(value))
        else:
            key = value
        if key in seen:
            continue
        seen.add(key)
        unique.append(value)
    return tuple(unique)


def resolve_eppi_gold_candidates(
    output_data_type: AttributeType,
    *,
    additional_text: str,
    highlight_spans: Sequence[str] | None = None,
    gold_field: EppiGoldField = EppiGoldField.additional_text,
    stored_output_data: object = _STORED_OUTPUT_UNSET,
) -> tuple[object, ...]:
    """
    Choose the gold values evaluation compares with the model.

    Boolean, list, and dict gold ignore ``gold_field`` and stay on the value
    stored from the info box (code presence for booleans). String, integer,
    and float use ``gold_field``:

    - ``additional_text``: the stored ``output_data`` when given, otherwise
      :func:`eppi_output_data_from_eppi_fields`.
    - ``item_attribute_full_text_details``: one parsed value per cleaned
      highlight span. No usable span yields the type's missing default.
    - ``either``: the info box, when it parses, plus every usable span.

    A token inside a longer field is not extracted. ``Norway`` does not match
    a recruitment sentence, and ``235`` does not match ``235 smokers``.

    Args:
        output_data_type: Attribute type being scored.
        additional_text: EPPI info-box text.
        highlight_spans: Cleaned highlight spans. ``None`` is treated as none.
        gold_field: Which EPPI field supplies string, integer, and float gold.
        stored_output_data: Gold ``output_data`` already stored on the
            annotation. Omit it to derive the info-box value from
            ``additional_text``.

    Returns:
        One or more values eligible to score. Never empty.

    """
    use_stored_info_box = (
        output_data_type not in _SCALAR_GOLD_TYPES
        or gold_field == EppiGoldField.additional_text
    )
    if use_stored_info_box:
        if stored_output_data is not _STORED_OUTPUT_UNSET:
            return (stored_output_data,)
        return (
            eppi_output_data_from_eppi_fields(
                output_data_type,
                additional_text=additional_text,
            ),
        )

    texts: list[str] = []
    if gold_field == EppiGoldField.either:
        info_box = (additional_text or "").strip()
        if info_box:
            texts.append(info_box)
    texts.extend(
        [span.strip() for span in (highlight_spans or []) if span and span.strip()]
    )

    parsed: list[EppiRawDataValue] = []
    for text in texts:
        value = _successful_scalar_value(output_data_type, text)
        if value is not None:
            parsed.append(value)
    unique = _dedupe_gold_candidates(parsed, output_data_type)
    if unique:
        return unique
    return (output_data_type.missing_annotation_default(),)


class EppiAnnotationConverter(AnnotationConverter):
    """
    A class to convert raw EPPI-Reviewer JSON annotations
    into structured Pydantic models.

    This converter handles the complex hierarchical
    structure of EPPI attributes by flattening
    them while preserving parent-child relationships
    through path information.
    """

    def __init__(
        self,
        base_output_dir: str | Path | None = DEFAULT_BASE_OUTPUT_DIR,
        attributes_filename: str = DEFAULT_ATTRIBUTES_FILENAME,
        documents_filename: str = DEFAULT_DOCUMENTS_FILENAME,
        annotated_documents_filename: str = DEFAULT_ANNOTATED_DOCUMENTS_FILENAME,
        attribute_mapping_filename: str = DEFAULT_ATTRIBUTE_MAPPING_FILENAME,
    ) -> None:
        """
        Initialise the converter with configurable output paths.
        Set self.OUTFILE_LOADERS mapping the outfiles to be read/written to a
        filename, and a TypeAdapter defining the type of Pydantic Model to
        read back in when deserialising.

        Args:
            output_dir: Base directory for saving processed files
            attributes_filename: Filename for attributes output
            documents_filename: Filename for documents output
            annotated_documents_filename: Filename for annotated documents output
            attribute_mapping_filename: Filename for attribute ID to label mapping

        """
        if base_output_dir is None:
            logger.debug(
                "`base_output_dir` set to None; "
                "converting to empty string for compatibility."
            )
            base_output_dir = ""
        self.base_output_dir = Path(base_output_dir)

        # extend below if adding more output files in `Outfiles`.
        self.OUTFILE_LOADERS: dict[Outfiles, tuple[str, TypeAdapter]] = {
            Outfiles.ATTRIBUTES: (
                attributes_filename,
                TypeAdapter(list[EppiAttribute]),
            ),
            Outfiles.DOCUMENTS: (
                documents_filename,
                TypeAdapter(list[EppiDocument]),
            ),
            Outfiles.ANNOTATED_DOCUMENTS: (
                annotated_documents_filename,
                TypeAdapter(list[EppiGoldStandardAnnotatedDocument]),
            ),
            Outfiles.ATTRIBUTE_LABEL_MAPPING: (
                attribute_mapping_filename,
                TypeAdapter(dict[int, str]),
            ),
        }

    @property
    def processed_data_type(self) -> type[ProcessedEppiAnnotationData]:
        """Return ProcessedEppiAnnotationData."""
        return ProcessedEppiAnnotationData

    def flatten_attributes_hierarchy(
        self, attributes_list: list[dict[str, Any]], parent_path: str = ""
    ) -> list[dict[str, Any]]:
        """
        Recursively flatten the hierarchical attributes structure.

        Args:
            attributes_list: List of attribute dictionaries from the JSON
            parent_path: Path to the parent attribute (for hierarchy tracking)

        Returns:
            List of flattened attribute dictionaries with hierarchy information

        """
        flattened = []

        for attr in attributes_list:
            # extract children before modifying  dict
            child_attributes = attr.get("Attributes", {}).get("AttributesList", [])

            attr["hierarchy_path"] = parent_path
            attr["hierarchy_level"] = (
                len(parent_path.split(" > ")) if parent_path else 0
            )
            attr["is_leaf"] = not bool(child_attributes)

            flattened.append(attr)

            # recursive extension
            if child_attributes:
                current_path = (
                    f"{parent_path} > {attr.get('AttributeName', '')}"
                    if parent_path
                    else attr.get("AttributeName", "")
                )
                flattened.extend(
                    self.flatten_attributes_hierarchy(child_attributes, current_path)
                )

        return flattened

    def _extract_attributes_from_codesets(
        self, raw_data: EppiRawData
    ) -> list[dict[str, Any]]:
        """Extract and flatten attributes from CodeSets using structured models."""
        return raw_data.extract_all_attributes(self.flatten_attributes_hierarchy)

    def convert_to_eppi_attributes(
        self,
        flattened_attributes: list[dict[str, Any]],
        set_attribute_type: AttributeType | None = None,
    ) -> list[EppiAttribute]:
        """
        Convert flattened attribute data to EppiAttribute models.

        Args:
            flattened_attributes: List of flattened attribute dictionaries

        Returns:
            List of EppiAttribute models

        """
        out = []
        for att_dict in flattened_attributes:
            if "AttributeId" not in att_dict:
                att_dict["AttributeId"] = 0
            new_attribute = EppiAttribute(**att_dict)
            if set_attribute_type:
                logger.debug(
                    f"setting custom attribute type {set_attribute_type.value} "
                    f"for attribute {new_attribute.attribute_id}"
                )
                new_attribute.output_data_type = set_attribute_type
            out.append(new_attribute)
        return out

    def _process_text_details(
        self, text_details: list[dict[str, Any]]
    ) -> tuple[list[str], list[EppiItemAttributeFullTextDetails]]:
        """
        Process ItemAttributeFullTextDetails to extract texts and create detail objects.

        Args:
            text_details: List of text detail dictionaries from EPPI JSON

        Returns:
            Tuple of (extracted_texts, item_attribute_details)

        """
        extracted_texts = []
        item_attribute_details = []

        for text_detail in text_details:
            text = text_detail.get("Text", "")
            if text:
                extracted_texts.append(text)

            detail = EppiItemAttributeFullTextDetails(
                item_document_id=text_detail.get("ItemDocumentId"),
                text=text,
                item_arm=text_detail.get("ItemArm", ""),
            )
            item_attribute_details.append(detail)

        return extracted_texts, item_attribute_details

    def _convert_single_annotation(
        self,
        annotation: dict[str, Any],
        attributes_lookup: dict[int, EppiAttribute],
        attribute_id_to_label: dict[int, str] | None = None,
    ) -> EppiGoldStandardAnnotation:
        """
        Convert a single annotation dictionary to EppiGoldStandardAnnotation.

        Args:
            annotation: Single annotation dictionary from EPPI JSON
            attributes_lookup: Lookup dictionary for attributes
            attribute_id_to_label: Mapping from attribute ID to label

        Returns:
            EppiGoldStandardAnnotation model

        Note:
            If attribute is not found in lookup, creates a basic attribute using
            the attribute_id_to_label mapping. All annotations from JSON are
            marked as HUMAN type. ``raw_data`` follows
            :func:`eppi_output_data_from_eppi_fields` (booleans from code presence;
            other types from ``AdditionalText`` only).

        """
        text_details = annotation.get("ItemAttributeFullTextDetails", [])
        _extracted_texts, item_attribute_details = self._process_text_details(
            text_details
        )

        # Look up the attribute from the attributes list
        if (attribute_id := annotation.get("AttributeId")) is None:
            missing_attr_id_msg = (
                "Annotation is missing required field 'AttributeId'. "
                "All annotations must have an AttributeId."
            )
            raise ValueError(missing_attr_id_msg)

        # find attribute in attributes_lookup
        if (attribute := attributes_lookup.get(attribute_id)) is None:
            attr_not_found_msg = (
                f"Attribute with ID {attribute_id} not found in attributes list. "
                "All annotations must reference a valid attribute from the CodeSets."
            )
            raise ValueError(attr_not_found_msg)

        # ensure the attribute has the correct label from the mapping if available
        if attribute_id_to_label is not None and attribute_id in attribute_id_to_label:
            attribute.attribute_label = attribute_id_to_label[attribute_id]

        additional_text = str(annotation.get("AdditionalText", "") or "")
        typed_raw_data: bool | str | int | float | list[Any] | dict[str, Any] = (
            eppi_output_data_from_eppi_fields(
                attribute.output_data_type, additional_text=additional_text
            )
        )

        return EppiGoldStandardAnnotation(
            attribute=attribute,
            additional_text=annotation.get("AdditionalText", ""),
            arm_id=annotation.get("ArmId"),
            arm_title=annotation.get("ArmTitle", ""),
            arm_description=annotation.get("ArmDescription", ""),
            raw_data=typed_raw_data,
            annotation_type=AnnotationType.HUMAN,
            item_attribute_full_text_details=item_attribute_details,
        )

    def _merge_raw_values(
        self, existing: SUPPORTED_TYPES, new: SUPPORTED_TYPES
    ) -> SUPPORTED_TYPES:
        """Merge the raw_data of duplicated annotations."""
        if existing is None:
            return new
        if new is None:
            return existing
        if isinstance(existing, list) and isinstance(new, list):
            return existing + new
        if isinstance(existing, dict) and isinstance(new, dict):
            return {**existing, **new}

        return f"{existing};;; {new}"

    def convert_to_eppi_annotations(
        self,
        annotations_data: list[dict[str, Any]],
        attributes_lookup: dict[int, EppiAttribute],
        attribute_id_to_label: dict[int, str] | None = None,
    ) -> list[EppiGoldStandardAnnotation]:
        """
        Convert several dicts to a list of EppiGoldStandardAnnotations.

        Args:
            annotations_data: List of human, gold standard
                annotation dicts from EPPI JSON
            document: The document these annotations belong to
            attributes_lookup: Lookup dictionary for attributes
            attribute_id_to_label: Mapping from attribute ID to label

        Returns:
            List of EppiGoldStandardAnnotation models

        """
        results = []
        for annotation in annotations_data:
            try:
                converted = self._convert_single_annotation(
                    annotation, attributes_lookup, attribute_id_to_label
                )
                results.append(converted)
            except ValueError as e:
                logger.warning(f"Skipping annotation due to error: {e}")
                continue
        return results

    def dedup_annotations(
        self, annotations: list[EppiGoldStandardAnnotation]
    ) -> list[EppiGoldStandardAnnotation]:
        """Merge annotations with the same attribute id."""
        merged: dict[int, EppiGoldStandardAnnotation] = {}

        for ann in annotations:
            attr_id = ann.attribute.attribute_id

            if attr_id not in merged:
                merged[attr_id] = ann
                continue

            target = merged[attr_id]

            target.raw_data = self._merge_raw_values(target.raw_data, ann.raw_data)

            if ann.additional_text:
                existing_text = target.additional_text or ""
                target.additional_text = f"{existing_text};;; {ann.additional_text}"

        return list(merged.values())

    def process_annotation_file(
        self,
        file_path: str | Path,
        set_attribute_type: str | AttributeType | None = None,
    ) -> ProcessedEppiAnnotationData:
        """
        Process a complete annotation file and return structured data.

        Args:
            file_path: Path to the JSON annotation file
            set_attribute_type: custom AttributeType to set for incoming annotations.

        Returns:
            ProcessedAnnotationData containing all processed data

        """
        logger.info(f"Processing annotation file: {file_path}")

        with Path(file_path).open("r", encoding="utf-8") as f:
            data: dict = json.load(f)

        raw_data = EppiRawData.model_validate(data)

        all_attributes_raw = self._extract_attributes_from_codesets(raw_data)

        if isinstance(set_attribute_type, str):
            set_attribute_type = AttributeType(set_attribute_type)
        attributes = self.convert_to_eppi_attributes(
            flattened_attributes=all_attributes_raw,
            set_attribute_type=set_attribute_type,
        )

        attributes_lookup: dict[int, EppiAttribute] = {
            attr.attribute_id: attr for attr in attributes
        }

        attribute_id_to_label: dict[int, str] = {
            attr.attribute_id: attr.attribute_label for attr in attributes
        }

        annotated_documents = []
        all_annotations = []
        documents_by_item_id: dict[int, EppiDocument] = {}

        # Process each reference with its annotations directly
        # Annotations are already nested within their parent reference
        for reference in data.get("References", []):
            item_id = reference.get("ItemId")
            if item_id is None:
                continue

            # Create or retrieve document using ItemId as unique identifier
            if item_id not in documents_by_item_id:
                document = EppiDocument.model_validate(reference)
                document.init_document_identity()
                documents_by_item_id[item_id] = document
            else:
                document = documents_by_item_id[item_id]

            # Get annotations directly from this reference's Codes array
            reference_codes = reference.get("Codes", [])
            if reference_codes:
                annotations = self.convert_to_eppi_annotations(
                    reference_codes,
                    attributes_lookup,
                    attribute_id_to_label,
                )

                annotations = self.dedup_annotations(annotations)

                annotated_doc = EppiGoldStandardAnnotatedDocument(
                    document=document, annotations=annotations
                )

                annotated_documents.append(annotated_doc)
                all_annotations.extend(annotations)

        logger.info(
            f"Processed {len(attributes)} attributes,"
            f" {len(documents_by_item_id)} documents, "
            f"{len(all_annotations)} annotations,"
            f" {len(annotated_documents)} annotated documents"
        )

        return ProcessedEppiAnnotationData(
            attributes=attributes,
            documents=list(documents_by_item_id.values()),
            annotations=all_annotations,
            annotated_documents=annotated_documents,
            attribute_id_to_label=attribute_id_to_label,
            raw_data=raw_data,
        )
