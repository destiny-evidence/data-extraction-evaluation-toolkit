"""Build, save and load the DSPy program used for extraction."""

import functools
from pathlib import Path
from typing import Any

from deet.data_models.base import Attribute, attribute_response_key
from deet.optimisers.dspy_setup import require_dspy

SCREENING_FIELD_NAME = "include"
SCREENING_FIELD_DESC = (
    "Whether the study should be included in the meta-analysis pool."
    " true (1) = include, false (0) = exclude."
)


def attribute_field_name(attribute: Attribute, *, screening: bool = False) -> str:
    """
    Return the DSPy field name for an attribute.

    Args:
        attribute: The attribute.
        screening: If True, the single screening output is called ``include``.
            Otherwise the name is ``attribute_<id>``, e.g. ``attribute_1234``.

    Returns:
        The field name.

    """
    if screening:
        return SCREENING_FIELD_NAME
    return attribute_response_key(attribute.attribute_id)


def build_instructions(system_prompt: str, attributes: list[Attribute]) -> str:
    """
    Build the seed instructions that GEPA will rewrite.

    The attribute prompts go into the instructions on purpose: GEPA rewrites the
    signature instructions, not field descriptions, and for screening the criteria
    live in the attribute prompt.

    Args:
        system_prompt: The system prompt the extraction starts from.
        attributes: Attributes to extract, in output order.

    Returns:
        The instructions text, one ``###`` block per attribute.

    """
    blocks = [system_prompt]
    for attribute in attributes:
        body = attribute.prompt or attribute.attribute_label
        blocks.append(
            f"### {attribute_field_name(attribute)}"
            f" ({attribute.attribute_label})\n{body}"
        )
    return "\n\n".join(blocks)


def build_signature(attributes: list[Attribute], instructions: str) -> type:
    """
    Build a DSPy signature with one input (the document) and one output per attribute.

    Args:
        attributes: Attributes to extract.
        instructions: The signature instructions.

    Returns:
        A ``dspy.Signature`` subclass.

    """
    dspy = require_dspy()
    fields: dict[str, tuple[type, Any]] = {
        "context": (str, dspy.InputField(desc="The document to read.")),
    }
    for attribute in attributes:
        fields[attribute_field_name(attribute)] = (
            attribute.output_data_type.to_python_type(),
            dspy.OutputField(desc=attribute.attribute_label),
        )
    return dspy.make_signature(fields, instructions, signature_name="DeetExtraction")


def build_screening_signature(attributes: list[Attribute], instructions: str) -> type:
    """
    Build a DSPy signature for a single include/exclude screening decision.

    The one output is called ``include`` and is a ``bool`` (true = include in the
    meta-analysis pool, false = exclude), whatever the attribute's own data type.

    Args:
        attributes: Exactly one attribute, the screening decision.
        instructions: The signature instructions.

    Returns:
        A ``dspy.Signature`` subclass.

    Raises:
        ValueError: If ``attributes`` does not hold exactly one attribute.

    """
    if len(attributes) != 1:
        msg = (
            f"A screening signature needs exactly one attribute, got {len(attributes)}."
        )
        raise ValueError(msg)
    dspy = require_dspy()
    fields: dict[str, tuple[type, Any]] = {
        "context": (str, dspy.InputField(desc="The document to read.")),
        SCREENING_FIELD_NAME: (bool, dspy.OutputField(desc=SCREENING_FIELD_DESC)),
    }
    return dspy.make_signature(fields, instructions, signature_name="DeetScreening")


@functools.cache
def _program_class() -> type:
    """Create the ``ExtractionProgram`` class once, after dspy is imported."""
    dspy: Any = require_dspy()

    class ExtractionProgram(dspy.Module):
        """One chain-of-thought predictor that answers every attribute."""

        def __init__(self, signature: type) -> None:
            super().__init__()
            self.extract = dspy.ChainOfThought(signature)

        def forward(self, context: str) -> Any:  # noqa: ANN401
            """Run the extraction on one document."""
            return self.extract(context=context)

    return ExtractionProgram


def build_program(
    attributes: list[Attribute],
    instructions: str,
    *,
    screening: bool = False,
) -> Any:  # noqa: ANN401
    """
    Build an extraction program with the given instructions.

    Args:
        attributes: Attributes to extract.
        instructions: The signature instructions.
        screening: If True, use ``build_screening_signature`` (one boolean
            ``include`` output) instead of ``build_signature``.

    Returns:
        A ``dspy.Module`` (typed as Any so dspy stays out of the signature).

    """
    signature = (
        build_screening_signature(attributes, instructions)
        if screening
        else build_signature(attributes, instructions)
    )
    return _program_class()(signature)


def predictor_instructions(program: Any) -> dict[str, str]:  # noqa: ANN401
    """Return the instruction text of each predictor in a program, keyed by name."""
    return {
        name: predictor.signature.instructions
        for name, predictor in program.named_predictors()
    }


def save_program(program: Any, path: Path) -> None:  # noqa: ANN401
    """
    Save the program state as JSON. Never saves the whole program with pickle.

    Args:
        program: The program to save.
        path: Destination ``.json`` file.

    """
    program.save(str(path))


def load_program(
    attributes: list[Attribute],
    instructions: str,
    path: Path,
    *,
    screening: bool = False,
) -> Any:  # noqa: ANN401
    """
    Build a program and restore its saved state (including optimised instructions).

    Args:
        attributes: Attributes the program was built for.
        instructions: Seed instructions, overwritten by the saved state.
        path: The JSON file written by ``save_program``.
        screening: Whether the program was built with the screening signature.

    Returns:
        The loaded ``dspy.Module``.

    """
    program = build_program(attributes, instructions, screening=screening)
    program.load(str(path))
    return program
