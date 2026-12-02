"""Convert deet documents and gold-standard annotations into DSPy examples."""

from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger

from deet.data_models.base import (
    AnnotationType,
    Attribute,
    AttributeType,
    GoldStandardAnnotation,
)
from deet.data_models.documents import ContextType, Document
from deet.data_models.processed_gold_standard_annotations import (
    ProcessedAnnotationData,
)
from deet.exceptions import NoAbstractError
from deet.optimisers.balancing.base import SyntheticExample
from deet.optimisers.dspy_setup import require_dspy
from deet.optimisers.program import attribute_field_name


def document_context(document: Document, context_type: ContextType) -> str | None:
    """
    Set and return the context text for a document, as the extractor does.

    Mirrors ``BaseDataExtractor._process_document``. That method is not changed.

    Args:
        document: The document. Its ``context`` is set in place.
        context_type: Whether to use the abstract or the full text.

    Returns:
        The context string, or ``None`` if no context could be built.

    """
    try:
        if context_type == ContextType.ABSTRACT_ONLY:
            document.set_abstract_context()
        elif context_type == ContextType.FULL_DOCUMENT:
            document.context = document.safe_parsed_document.text
    except NoAbstractError as e:
        logger.warning(f"No context for {document.name}: {e}")
        return None

    context = document.context
    if isinstance(context, list):
        context = " ".join(context)
    return context


def build_examples(
    processed: ProcessedAnnotationData,
    documents: Sequence[Document],
    attributes: list[Attribute],
    context_type: ContextType,
    *,
    screening: bool = False,
) -> dict[int, Any]:
    """
    Build one labelled DSPy example per document that has gold annotations.

    Args:
        processed: Processed gold-standard annotations (the labels).
        documents: Prepared documents to build examples from.
        attributes: Attributes to label.
        context_type: How to build each document's context.
        screening: If True, the label field is called ``include``.

    Returns:
        ``dspy.Example`` objects keyed by document id. The ``context`` field is the
        only input. The ``document_id`` field is a label, not an input.

    """
    dspy = require_dspy()
    gold_by_id = {
        ad.document.safe_identity.document_id: ad
        for ad in processed.annotated_documents
    }

    examples: dict[int, Any] = {}
    for document in documents:
        doc_id = document.safe_identity.document_id
        if doc_id is None or doc_id not in gold_by_id:
            logger.warning(f"No gold annotations for document {doc_id}; skipping.")
            continue
        context = document_context(document, context_type)
        if context is None:
            logger.warning(f"Empty context for document {doc_id}; skipping.")
            continue

        labels = {
            attribute_field_name(a, screening=screening): gold_by_id[doc_id]
            .get_attribute_annotation(a)
            .output_data
            for a in attributes
        }
        examples[doc_id] = dspy.Example(
            context=context,
            document_id=doc_id,
            **labels,
        ).with_inputs("context")
    return examples


def build_synthetic_examples(
    rows: Sequence[SyntheticExample],
    examples: Mapping[int, Any],
) -> dict[int, Any]:
    """
    Turn synthetic includes into DSPy examples, keyed by their synthetic ID.

    Each one is a copy of its source's example, so it has the same label fields and
    input keys. Only the context (the rewritten abstract) and the document ID change.
    """
    return {
        row.synthetic_id: examples[row.source_doc_id].copy(
            context=row.context, document_id=row.synthetic_id
        )
        for row in rows
    }


def prediction_to_annotations(
    prediction: Any,  # noqa: ANN401
    attributes: list[Attribute],
    *,
    include_reasoning: bool,
    screening: bool = False,
) -> list[GoldStandardAnnotation]:
    """
    Turn a DSPy prediction into LLM gold-standard annotations, one per attribute.

    Args:
        prediction: The ``dspy.Prediction`` returned by the program.
        attributes: Attributes that were extracted.
        include_reasoning: Whether to keep the chain-of-thought reasoning.
        screening: If True, read the ``include`` field. A boolean answer is stored
            as 0/1 when the attribute is an integer.

    Returns:
        One ``GoldStandardAnnotation`` per attribute.

    """
    reasoning = getattr(prediction, "reasoning", None) if include_reasoning else None
    if reasoning is not None:
        # dspy wraps reasoning in a Reasoning type; annotations need plain text.
        reasoning = str(getattr(reasoning, "content", reasoning))
    annotations = []
    for attribute in attributes:
        raw = getattr(
            prediction, attribute_field_name(attribute, screening=screening), None
        )
        if (
            screening
            and isinstance(raw, bool)
            and attribute.output_data_type == AttributeType.INTEGER
        ):
            raw = int(raw)
        annotations.append(
            GoldStandardAnnotation(
                attribute=attribute,
                raw_data=raw,
                annotation_type=AnnotationType.LLM,
                additional_text=None,
                reasoning=reasoning,
            )
        )
    return annotations
