"""Extractor that runs a compiled DSPy program (opt-in; needs the ``dspy`` extra)."""

import threading
from pathlib import Path
from typing import Any

from deet.data_models.base import Attribute
from deet.data_models.documents import ContextType
from deet.data_models.extraction import DocumentExtractionResult
from deet.extractors.base_extractor import (
    BaseDataExtractor,
    DataExtractionConfig,
    _model_string_for_tokenisation,
)
from deet.utils.timing import measure_elapsed


def _sum_usage(usage: dict[str, Any], key: str) -> int:
    """Sum one token count over every model in a DSPy usage dict (``None`` is 0)."""
    return sum(
        int(entry.get(key) or 0) for entry in usage.values() if isinstance(entry, dict)
    )


class DSPyDataExtractor(BaseDataExtractor):
    """Extract with a compiled DSPy program instead of a hand-written prompt."""

    def __init__(self, config: DataExtractionConfig) -> None:
        """Initialise the extractor. Needs neither dspy nor ``program_path`` yet."""
        super().__init__(config)
        self.model = _model_string_for_tokenisation(config.provider, config.model)
        self._lock = threading.Lock()
        self._programs: dict[tuple[int, ...], Any] = {}
        self._lm: Any = None

    def extract_from_document(
        self,
        attributes: list[Attribute],
        filter_attribute_ids: list[int] | None = None,
        *,
        payload: str | None = None,
        md_path: Path | None = None,
        context_type: ContextType | None = None,
    ) -> DocumentExtractionResult:
        """
        Extract data from a single document with the compiled program.

        Args:
            attributes: List of attributes to extract.
            filter_attribute_ids: Optional attribute ids to restrict extraction to.
            payload: Document text to extract from. Required if md_path not set.
            md_path: Path to a markdown file to read as payload.
            context_type: Override config context type; if None, use config default.

        Returns:
            DocumentExtractionResult with annotations, messages, token counts,
            cost, model name, LLM call duration and timestamp.

        Raises:
            ValueError: If neither or both of payload and md_path are given.
            ValueError: If no attributes are selected for extraction after filtering.
            ValueError: If the config has no ``program_path``.

        """
        from deet.optimisers.dspy_setup import require_dspy  # noqa: PLC0415
        from deet.optimisers.examples import prediction_to_annotations  # noqa: PLC0415

        payload = self._resolve_payload(payload=payload, md_path=md_path)
        selected = self._select_attributes(attributes, filter_attribute_ids)
        context = self._prepare_context(payload=payload, context_type=context_type)
        program = self._get_program(selected)
        dspy = require_dspy()

        with (
            dspy.context(lm=self._lm, track_usage=True),
            measure_elapsed() as llm_timer,
        ):
            prediction = program(context=context)
        usage = prediction.get_lm_usage() or {}

        messages = self._render_messages(program, context)

        return DocumentExtractionResult(
            annotations=prediction_to_annotations(
                prediction,
                selected,
                include_reasoning=self.config.include_reasoning,
                screening=self.config.dspy_screening,
            ),
            messages=messages,
            input_tokens=_sum_usage(usage, "prompt_tokens"),
            output_tokens=_sum_usage(usage, "completion_tokens"),
            model=self.model,
            llm_call_seconds=llm_timer.seconds,
        )

    def _get_program(self, selected: list[Attribute]) -> Any:  # noqa: ANN401
        """
        Return the compiled program for these attributes, loading it once.

        Args:
            selected: Attributes the program must answer.

        Returns:
            The loaded ``dspy.Module``.

        Raises:
            ValueError: If the config has no ``program_path``.

        """
        from deet.optimisers.dspy_setup import build_task_lm  # noqa: PLC0415
        from deet.optimisers.program import (  # noqa: PLC0415
            build_instructions,
            load_program,
        )

        with self._lock:
            if self.config.program_path is None:
                msg = (
                    "DSPy extraction needs `program_path` in the config; it is written"
                    " by `deet experiments optimise`."
                )
                raise ValueError(msg)
            if self._lm is None:
                self._lm = build_task_lm(self.config)

            key = tuple(a.attribute_id for a in selected)
            if key not in self._programs:
                instructions = build_instructions(
                    str(self.config.prompt_config.system_prompt), selected
                )
                self._programs[key] = load_program(
                    selected,
                    instructions,
                    self.config.program_path,
                    screening=self.config.dspy_screening,
                )
            return self._programs[key]

    @staticmethod
    def _render_messages(program: Any, context: str) -> list[dict[str, Any]]:  # noqa: ANN401
        """
        Render the chat messages the program sends, without reading ``lm.history``.

        Thread-safe: the messages come from the adapter, not from shared LM state.
        """
        from dspy.adapters.base import prompt_to_openai_messages  # noqa: PLC0415

        from deet.optimisers.dspy_setup import require_dspy  # noqa: PLC0415

        dspy = require_dspy()
        predictor = next(p for _, p in program.named_predictors())
        prompt = dspy.ChatAdapter().format(
            signature=predictor.signature,
            demos=predictor.demos,
            inputs={"context": context},
        )
        return prompt_to_openai_messages(prompt)
