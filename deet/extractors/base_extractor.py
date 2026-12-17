"""Base data extraction module to be extended with different extraction methods."""

import json
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import StrEnum, auto
from functools import partial
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import Annotated, Any, cast

import yaml
from loguru import logger
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from deet.data_models.base import Attribute, AttributeType
from deet.data_models.documents import (
    ContextType,
    Document,
    GoldStandardAnnotatedDocument,
)
from deet.data_models.extraction import (
    DocumentExtractionFailure,
    DocumentExtractionResult,
    DocumentParsingStats,
    ExtractionRunMetadata,
    ExtractionRunOutput,
    PerDocumentExtractionStats,
)
from deet.data_models.taxonomy import ConceptPromptField
from deet.data_models.ui_schema import UI
from deet.evaluators.embeddings import DEFAULT_EMBEDDING_MODEL_NAME
from deet.evaluators.metrics import (
    DEFAULT_EDIT_DISTANCE_MATCH_THRESHOLD,
    DEFAULT_SEMANTIC_MATCH_THRESHOLD,
)
from deet.exceptions import (
    DocumentSkippedError,
    LitellmModelNotMappedError,
    NoDocumentsExtractedError,
    RepeatedDocumentFailuresError,
    RunAbortingError,
)
from deet.settings import (
    DEFAULT_LLM_MAX_CONTEXT_TOKENS_FALLBACK,
    DataExtractionSettings,
    DecisionApiType,
    LLMProvider,
)
from deet.ui.terminal.render import optional_progress
from deet.utils.tokenisation import (
    get_model_max_tokens,
)


def default_system_prompt() -> str:
    """Get default system prompt included in the package."""
    return (files("deet.prompts") / "system_prompt.txt").read_text()


class PromptConfig(BaseModel):
    """Configuration for prompts used in data extraction."""

    model_config = ConfigDict()

    system_prompt: str | Path = Field(
        description="System prompt that defines the task and role",
        default_factory=default_system_prompt,
    )

    decision_question_template: str = Field(
        default="Does this document concern $label? $prompt",
        description=(
            "Predicate question template for the decisions API."
            " Placeholders: $label and $prompt."
            " Attribute prompts ending in '?' are used unchanged;"
            " set to '$prompt' to pass all prompts through as-is."
        ),
    )

    @field_validator("decision_question_template", mode="after")
    @classmethod
    def check_decision_question_template(cls, value: str) -> str:
        """Check the template is valid and uses only $label and $prompt."""
        template = Template(value)
        unknown = set(template.get_identifiers()) - {"label", "prompt"}
        if not template.is_valid() or unknown:
            invalid_template = (
                f"Invalid decision_question_template {value!r}: only $label and"
                " $prompt are allowed; write a literal '$' as '$$'."
            )
            raise ValueError(invalid_template)
        return value

    @model_validator(mode="after")
    def load_system_prompt_file(self) -> "PromptConfig":
        """Load system prompt from file if Path provided."""
        if isinstance(self.system_prompt, Path):
            if not self.system_prompt.exists():
                sys_prompt_missing = f"sys prompt {self.system_prompt} not found."
                raise ValueError(sys_prompt_missing)
            logger.debug(f"Reading system prompt from {self.system_prompt}")
            self.system_prompt = self.system_prompt.read_text()

        return self


class ExtractionMethod(StrEnum):
    """Supported extraction methods, with each mapping to a data extractor."""

    LLM = auto()
    KEYWORD = auto()
    SEMANTIC = auto()
    HIERARCHICAL_TOP_DOWN = auto()


DEFAULT_MAX_CONSECUTIVE_FAILURES = 10


class DataExtractionConfig(BaseModel):
    """Configuration for data extraction tasks."""

    model_config = ConfigDict()

    method: ExtractionMethod = Field(
        default=ExtractionMethod.LLM,
        description="Extraction Method: defines the data extractor to use.",
    )

    # LLM
    provider: Annotated[
        LLMProvider,
        UI(
            help=(
                "Choose from a list of supported LLM providers: azure_ai for Azure"
                " AI Foundry, azure for classic Azure OpenAI resources."
            )
        ),
    ] = Field(default=LLMProvider.AZURE_AI, description="LLM Provider")
    max_workers: int = Field(
        default=1,
        ge=1,
        description=(
            "Number of documents to process concurrently. 1 = sequential;"
            " higher values parallelise the per-document"
            " LLM calls via a thread pool."
        ),
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description=(
            "Number of times a rate-limited, timed-out or 5xx LLM call is retried,"
            " with backoff, before the error is reported. Applies to OpenAI and"
            " Azure; litellm does not retry Ollama calls."
        ),
    )
    max_consecutive_failures: int = Field(
        default=DEFAULT_MAX_CONSECUTIVE_FAILURES,
        ge=1,
        description=(
            "Stop the run once this many documents in a row fail with the same"
            " unexpected error, since that usually means a setup problem (e.g."
            " Ollama not running). Capped at the number of documents, so a run"
            " where every document fails this way always stops."
        ),
    )
    model: Annotated[str, UI(help="The name of the LLM model you want to use.")] = (
        Field(
            default="gpt-5.6-luna",
            description="LLM model identifier used for completions.",
        )
    )
    decision_model: str | None = Field(
        default=None,
        description=(
            "Decision-model deployment name."
            " Setting it routes BOOL attributes to the decisions endpoint;"
            " all other attributes go to the chat-completion model."
            " Azure deployments only."
        ),
    )
    decision_api_type: DecisionApiType = Field(
        default=DecisionApiType.OPENAI,
        description=(
            "Azure decisions endpoint that serves decision_model."
            " 'openai': Azure's OpenAI-compatible route at api_base + '/openai',"
            " serving OpenAI-family deployments."
            " 'system_one': Microsoft's systemone endpoint,"
            " serving Microsoft decision models."
            " Sending a deployment to the wrong endpoint fails with model-not-found."
        ),
    )
    decision_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Probability threshold for decision-model boolean answers:"
            " True if probability >= threshold."
            " The raw probability is stored in the annotation's reasoning"
            " as a 4-decimal string."
        ),
    )
    semantic_similarity_threshold: float = Field(
        default=0.5, description="Threshold for matching sentences to prompt phrases"
    )
    temperature: float = Field(
        default=1.0,
        description="Sampling temperature for the LLM.",
        ge=0.0,
    )
    max_tokens: Annotated[
        int | None,
        UI(
            help=(
                "The maximum number of tokens in the LLM response. "
                "Leave blank for the provider default."
            )
        ),
    ] = Field(
        default=None,
        description=(
            "Maximum number of tokens to generate (Leave blank for provider default)."
        ),
    )

    max_context_tokens: Annotated[
        int | None,
        UI(help=("Maximum input context length (Leave blank for provider default).")),
    ] = Field(
        default=None,
        description=(
            "Maximum input context length in tokens (system + attributes + "
            "document). None = infer from model (litellm registry), else "
            f"{DEFAULT_LLM_MAX_CONTEXT_TOKENS_FALLBACK} via "
            "DEFAULT_LLM_MAX_CONTEXT_TOKENS_FALLBACK. Override to manage costs."
        ),
    )

    # Context
    default_context_type: Annotated[
        ContextType, UI(help="Where to extract data from.")
    ] = Field(
        default=ContextType.FULL_DOCUMENT, description="Type of context to provide"
    )

    truncate_on_overflow: Annotated[
        bool,
        UI(
            help=(
                "Select true to truncate documents longer than max_context_tokens. "
                "This will ensure extraction runs without crashing, but may mean"
                " some parts of the document are not seen by the LLM."
            )
        ),
    ] = Field(
        default=False,
        description=(
            "When True, automatically truncate context that exceeds "
            "max_context_tokens. When False (default), raise"
            " ContextTooLongError and skip the document."
        ),
    )

    # Prompt
    prompt_config: PromptConfig = Field(
        default_factory=PromptConfig, description="Prompt configuration"
    )

    dynamic_json_schema: bool = Field(
        default=True,
        description=(
            "If True, produce dynamic json schema with a key for each attribute"
            " and where each attribute response is typed (marginally more expensive but"
            " may be more likely to produce valid output)."
        ),
    )

    # Output
    include_reasoning: bool = Field(
        default=True, description="Include reasoning in output"
    )
    include_additional_text: bool = Field(
        default=True, description="Include additional text/citations in output"
    )

    vocab_prompt_locations: list[ConceptPromptField] = Field(
        default=[ConceptPromptField.DEFINITION, ConceptPromptField.SCOPE_NOTE],
        description="Concept fields used to set prompts from vocabulary.",
    )

    # Evaluation
    edit_distance_match_threshold: float = Field(
        default=DEFAULT_EDIT_DISTANCE_MATCH_THRESHOLD,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum normalised Levenshtein similarity (0-1) for a string pair "
            "to count as a match in edit_distance_match_rate. Omit from the "
            "config YAML to use the default."
        ),
        json_schema_extra={"skip_prompt": True},
    )
    enable_semantic_metrics: bool = Field(
        default=False,
        description=(
            "When True, score STRING attributes with semantic_match_rate. "
            "Requires the optional semantic extra (fastembed). Off by default."
        ),
        json_schema_extra={"skip_prompt": True},
    )
    semantic_match_threshold: float = Field(
        default=DEFAULT_SEMANTIC_MATCH_THRESHOLD,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum embedding cosine similarity (0-1) for a string pair "
            "to count as a match in semantic_match_rate."
        ),
        json_schema_extra={"skip_prompt": True},
    )
    embedding_model_name: str = Field(
        default=DEFAULT_EMBEDDING_MODEL_NAME,
        description="fastembed model id used for semantic_match_rate.",
        json_schema_extra={"skip_prompt": True},
    )

    vocabulary_path: Path | None = Field(
        default=None, description="Path to vocabulary file"
    )

    vocabulary_mapping_path: Path | None = Field(
        default=None,
        description="Path to json file mapping vocabulary concepts to column IDs",
    )

    @property
    def litellm_model(self) -> str:
        """Model string passed to litellm: the provider prefix and the model name."""
        return f"{self.provider}/{self.model}"

    @model_validator(mode="after")
    def populate_max_context_tokens_from_model(self) -> "DataExtractionConfig":
        """Populate max_context_tokens from model when not set."""
        if self.max_context_tokens is not None:
            return self
        try:
            inferred = get_model_max_tokens(self.litellm_model)
        except LitellmModelNotMappedError:
            inferred = None
        if inferred is not None:
            self.max_context_tokens = inferred
        else:
            # Use shared fallback when model max tokens cannot be inferred.
            self.max_context_tokens = DEFAULT_LLM_MAX_CONTEXT_TOKENS_FALLBACK
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> "DataExtractionConfig":
        """Load config object from a yaml file."""
        if not path.exists():
            not_found = f"Config file not found at: {path}"
            raise FileNotFoundError(not_found)

        return cls.model_validate(yaml.safe_load(path.read_text()))


class _ConsecutiveFailures:
    """
    Count documents in a row that failed with the same unexpected error type.

    Shared by the worker threads of one run. A success resets the count and a
    different error type starts it again; known skips
    (``DocumentSkippedError``) leave it unchanged so they cannot mask a setup
    problem.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._count = 0
        self._error_type: type[Exception] | None = None
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._count = 0
            self._error_type = None

    def record(self, error: Exception) -> None:
        """Count a failure and stop the run once ``limit`` in a row match."""
        with self._lock:
            if type(error) is self._error_type:
                self._count += 1
            else:
                self._error_type = type(error)
                self._count = 1
            count = self._count
        if count >= self._limit:
            msg = (
                f"{count} documents in a row failed with the same unexpected "
                f"error, so the run was stopped. Last error: "
                f"{type(error).__name__}: {error}\n\nThis usually means a setup "
                "problem rather than bad documents. Check that the LLM endpoint "
                "is reachable (e.g. that Ollama is running) and see the errors "
                "logged above."
            )
            raise RepeatedDocumentFailuresError(msg) from error


@dataclass(frozen=True)
class _ProcessedDocument:
    """One document's extraction result plus the fields the batch loop reassembles."""

    document: Document
    doc_id: str
    result: DocumentExtractionResult
    stats: PerDocumentExtractionStats


@dataclass(frozen=True)
class _FailedDocument:
    """A document that was skipped or failed, for the run metadata."""

    doc_id: str
    failure: DocumentExtractionFailure


def _document_key(document: Document) -> str:
    """Return the key a document is listed under in the run metadata."""
    try:
        return str(document.safe_identity.document_id)
    except RuntimeError:
        return document.name


def _stopped_run_summary(*, extracted: int, failed: int, total: int) -> str:
    """Describe how far a run got before it stopped."""
    not_tried = total - extracted - failed
    return (
        f"Run stopped: extracted {extracted} of {total} documents "
        f"({failed} failed, {not_tried} not tried)."
    )


def _failure_from(error: Exception) -> DocumentExtractionFailure:
    return DocumentExtractionFailure(
        error_type=type(error).__name__, message=str(error)
    )


_Outcome = _ProcessedDocument | _FailedDocument


@dataclass
class _CollectedResults:
    """Successful and failed documents from a run, with token and cost totals."""

    annotated_documents: list[GoldStandardAnnotatedDocument] = field(
        default_factory=list
    )
    failed_documents: dict[str, DocumentExtractionFailure] = field(default_factory=dict)
    prompt_payloads: dict[str, Any] = field(default_factory=dict)
    per_document: dict[str, PerDocumentExtractionStats] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float | None = None

    @classmethod
    def from_outcomes(cls, outcomes: list[_Outcome | None]) -> "_CollectedResults":
        """
        Collect outcomes in input order.

        ``None`` marks a document not processed before the run stopped; it
        appears in neither ``annotated_documents`` nor ``failed_documents``.
        """
        results = cls()
        for outcome in outcomes:
            if outcome is not None:
                results.add(outcome)
        return results

    def add(self, outcome: _Outcome) -> None:
        """Record one document's outcome."""
        if isinstance(outcome, _FailedDocument):
            self.failed_documents[outcome.doc_id] = outcome.failure
            return
        result = outcome.result
        self.annotated_documents.append(
            GoldStandardAnnotatedDocument(
                document=outcome.document, annotations=result.annotations
            )
        )
        self.prompt_payloads[outcome.doc_id] = result.messages
        self.per_document[outcome.doc_id] = outcome.stats
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.cached_input_tokens += result.cached_input_tokens
        if result.total_cost_usd is not None:
            self.cost_usd = (self.cost_usd or 0.0) + result.total_cost_usd

    def to_run_output(
        self, model: str | None, stopped_by: RunAbortingError | None
    ) -> ExtractionRunOutput:
        """Build the run output, recording the error that stopped the run, if any."""
        return ExtractionRunOutput(
            annotated_documents=self.annotated_documents,
            metadata=ExtractionRunMetadata(
                model=model,
                total_input_tokens=self.input_tokens,
                total_output_tokens=self.output_tokens,
                total_cached_input_tokens=self.cached_input_tokens,
                total_cost_usd=(
                    round(self.cost_usd, 6) if self.cost_usd is not None else None
                ),
                per_document=self.per_document,
                failed_documents=self.failed_documents,
                stopped_by=(
                    _failure_from(stopped_by) if stopped_by is not None else None
                ),
            ),
        )


def _no_documents_extracted(
    results: _CollectedResults,
) -> NoDocumentsExtractedError | None:
    """
    Return an error if documents were processed but none succeeded.

    An empty input is not a failure; documents that all failed or were
    skipped are. The message counts the reasons.
    """
    if results.annotated_documents or not results.failed_documents:
        return None
    counts = Counter(
        failure.error_type for failure in results.failed_documents.values()
    )
    reasons = ", ".join(f"{n} x {error_type}" for error_type, n in counts.most_common())
    msg = (
        "No documents were extracted: every document failed or was skipped "
        f"({reasons}).\n\nSee the warnings and errors logged above, or "
        "failed_documents in the saved run metadata."
    )
    return NoDocumentsExtractedError(msg)


def _run_in_input_order(
    documents: list[Document],
    max_workers: int,
    process: Callable[[int, Document], tuple[int, _Outcome]],
    *,
    show_progress: bool,
) -> tuple[list[_Outcome | None], RunAbortingError | None]:
    """
    Process every document and return the outcomes in input order.

    Threads finish in any order, so each outcome is placed by its index. The
    progress bar advances once per finished document.

    A ``RunAbortingError`` stops the run but is returned rather than raised,
    so the caller can save documents that already finished (and were paid
    for) before raising it. Documents not processed by then are ``None``.
    """
    outcomes: list[_Outcome | None] = [None] * len(documents)
    completed = _iter_completed(documents, max_workers, process)
    try:
        with optional_progress(documents, show_progress=show_progress) as tracked:
            for _ in tracked:
                index, outcome = next(completed)
                outcomes[index] = outcome
    except RunAbortingError as e:
        return outcomes, e
    return outcomes, None


def _iter_completed(
    documents: list[Document],
    max_workers: int,
    process: Callable[[int, Document], tuple[int, _Outcome]],
) -> Iterator[tuple[int, _Outcome]]:
    """
    Yield `(index, result)` pairs as each document finishes extraction.

    With `max_workers == 1`, runs `process` sequentially in input order.
    Otherwise submits every document to a `ThreadPoolExecutor` and yields
    each pair as it completes — so completion order is non-deterministic,
    and the caller uses `index` to restore input order.

    If an error stops the iteration, queued documents are cancelled, because
    leaving the pool waits for every submitted future; only documents already
    running finish.
    """
    if max_workers == 1:
        for i, document in enumerate(documents):
            yield process(i, document)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(process, i, document)
                for i, document in enumerate(documents)
            ]
            try:
                for future in as_completed(futures):
                    yield future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise


class BaseDataExtractor(ABC):
    """Abstract Base Class defining common methods for data extractors."""

    def __init__(
        self,
        config: DataExtractionConfig,
        settings: DataExtractionSettings | None = None,
    ) -> None:
        """Initialise with data extraction config and optional settings."""
        self.config = config
        self.settings = settings

    SUPPORTED_ATTRIBUTE_TYPES: frozenset[AttributeType] | None = None

    def _prepare_context(
        self,
        payload: str,
        context_type: ContextType | None = None,
    ) -> str:
        """Prepare context based on context type."""
        ctx = (
            context_type
            if context_type is not None
            else self.config.default_context_type
        )
        logger.debug(f"Using context type: {ctx}")
        if ctx == ContextType.FULL_DOCUMENT:
            context = payload
            logger.debug(f"Using full document context (length: {len(str(context))})")
        elif ctx == ContextType.ABSTRACT_ONLY:
            context = payload
            logger.debug(f"Using abstract context (length: {len(str(context))})")
        elif ctx == ContextType.RAG_SNIPPETS:
            rag_not_impl = "rag-snippets context type is not implemented."
            raise NotImplementedError(rag_not_impl)
        elif ctx == ContextType.CUSTOM:
            custom_not_impl = "custom context type is not implemented."
            raise NotImplementedError(custom_not_impl)
        else:
            other_not_allowed = f"{ctx} context type is not allowed."
            raise ValueError(other_not_allowed)

        if isinstance(context, list):
            logger.debug(f"Converting list context to string (items: {len(context)})")
            context = " ".join(context)

        return context

    def _process_document(  # noqa: PLR0913
        self,
        index: int,
        document: Document,
        *,
        attributes: list[Attribute],
        filter_attribute_ids: list[int] | None,
        context_type: ContextType | None,
        parsing_by_doc: dict[str, DocumentParsingStats],
        failures: _ConsecutiveFailures,
    ) -> tuple[int, _ProcessedDocument | _FailedDocument]:
        """
        Run one document through ``self.extract_from_document``.

        Called once per document by ``_iter_completed`` sequentially when
        ``max_workers == 1``, otherwise on a ``ThreadPoolExecutor`` worker.

        Catches per-document errors so one bad document doesn't crash the whole batch.
        A ``RunAbortingError`` is re-raised, since it would fail every document.
        After ``config.max_consecutive_failures`` documents in a row fail with the
        same unexpected error type, a ``RepeatedDocumentFailuresError`` stops the
        run.

        Args:
            index: Position of this document in the input list, echoed back in the
                return so callers can restore input order when this != completion order.
            document: The document to process; its `context` is set in place according
                to `context_type` before extraction.
            attributes: Attributes to extract.
            filter_attribute_ids: Optional attribute IDs to filter by, or None.
            context_type: How to build ``document.context``
            parsing_by_doc: Per-document parsing stats keyed by document ID.
            failures: The run's count of consecutive unexpected failures.

        Returns:
            `(index, result)`: `index` is echoed back unchanged so the caller
            can restore input order from completion order; `result` is a
            `_ProcessedDocument` on success, or a `_FailedDocument` recording the
            error when the document is skipped or extraction raises.

        """
        logger.info(f"Processing document: {document.name}")
        try:
            if context_type == ContextType.ABSTRACT_ONLY:
                document.set_abstract_context()
            elif context_type == ContextType.FULL_DOCUMENT:
                document.context = document.safe_parsed_document.text

            result = self.extract_from_document(
                attributes=attributes,
                filter_attribute_ids=filter_attribute_ids,
                payload=document.context,
                context_type=context_type,
            )
        except RunAbortingError:
            raise
        except DocumentSkippedError as e:
            logger.warning(f"Skipping {document.name}: {e}")
            return index, _FailedDocument(_document_key(document), _failure_from(e))
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to process {document.name}: {type(e).__name__}: {e}")
            logger.debug("Error details", exc_info=True)
            failures.record(e)
            return index, _FailedDocument(_document_key(document), _failure_from(e))

        failures.reset()

        doc_id_str = _document_key(document)
        parsing = parsing_by_doc.get(doc_id_str, DocumentParsingStats())
        return index, _ProcessedDocument(
            document=document,
            doc_id=doc_id_str,
            result=result,
            stats=PerDocumentExtractionStats(
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cached_input_tokens=result.cached_input_tokens,
                parsing_seconds=parsing.parsing_seconds,
                parsing_skipped=parsing.parsing_skipped,
                llm_call_seconds=result.llm_call_seconds,
            ),
        )

    def extract_from_documents(  # noqa: PLR0913, PLR0917
        self,
        attributes: list[Attribute],
        documents: Sequence[Document],
        filter_attribute_ids: list[int] | None = None,
        output_file: Path | None = None,
        context_type: ContextType | None = None,
        prompt_outfile: Path | None = None,
        document_parsing: dict[str, DocumentParsingStats] | None = None,
        *,
        show_progress: bool = False,
    ) -> ExtractionRunOutput:
        """
        Extract data from all documents.

        Documents are processed concurrently on ``config.max_workers`` threads,
        or sequentially when ``max_workers == 1``; results keep input order.
        A document that fails on its own is skipped with a warning and listed
        in the run metadata. An error that would fail every document stops the
        run, but documents already finished are still written to
        ``output_file`` and ``prompt_outfile`` first.

        Args:
            attributes: List of attributes to extract.
            documents: Sequence of Document instances (required).
            filter_attribute_ids: Optional list of attribute IDs to filter by.
            output_file: Optional path to save combined results JSON.
            context_type: Override config context type; if None, use config default.
            prompt_outfile: Optional path to write a single JSON object:
                keys are document IDs, values are prompt payload (messages).
            document_parsing: Optional per-document parsing stats from preparation.
            show_progress: Whether to show a progress bar.

        Returns:
            ExtractionRunOutput containing annotated documents and run metadata.

        Raises:
            RunAbortingError: When an error would fail every remaining document,
                or (``NoDocumentsExtractedError``) when no document succeeded.

        """
        if context_type is None:
            context_type = self.config.default_context_type
        documents = list(documents)
        process = partial(
            self._process_document,
            attributes=attributes,
            filter_attribute_ids=filter_attribute_ids,
            context_type=context_type,
            parsing_by_doc=document_parsing or {},
            failures=_ConsecutiveFailures(
                limit=max(1, min(self.config.max_consecutive_failures, len(documents)))
            ),
        )

        outcomes, aborting_error = _run_in_input_order(
            documents,
            max(1, self.config.max_workers),
            process,
            show_progress=show_progress,
        )
        results = _CollectedResults.from_outcomes(outcomes)
        aborting_error = aborting_error or _no_documents_extracted(results)
        run_output = results.to_run_output(self.config.model, aborting_error)
        self._write_outputs(
            run_output, results.prompt_payloads, output_file, prompt_outfile
        )

        if aborting_error is not None:
            logger.warning(
                _stopped_run_summary(
                    extracted=len(results.annotated_documents),
                    failed=len(results.failed_documents),
                    total=len(documents),
                )
            )
            raise aborting_error
        return run_output

    def _write_outputs(
        self,
        run_output: ExtractionRunOutput,
        prompt_payloads: dict[str, Any],
        output_file: Path | None,
        prompt_outfile: Path | None,
    ) -> None:
        """Write the run output and the prompt payloads, where paths are given."""
        if output_file is not None:
            self._save_results(run_output, output_file)
            logger.info(f"Combined LLM classifications written to: {output_file}")

        if prompt_outfile is not None:
            prompt_outfile.write_text(
                json.dumps(prompt_payloads, indent=2), encoding="utf-8"
            )
            logger.info(f"Prompt payloads saved to: {prompt_outfile}")

    def _resolve_payload(self, payload: str | None, md_path: Path | None) -> str:
        """
        Resolve document text from exactly one of payload or md_path.

        Raises:
            ValueError: If neither or both of payload and md_path are provided.
            FileNotFoundError: If md_path is given but does not exist.

        """
        if (payload is None) == (md_path is None):
            msg = "Exactly one of payload or md_path must be provided"
            raise ValueError(msg)
        if md_path is not None:
            if not md_path.exists():
                msg = f"Markdown file not found: {md_path}"
                raise FileNotFoundError(msg)
            return md_path.read_text(encoding="utf-8")
        return cast("str", payload)

    def _filter_attributes(
        self, attributes: list[Attribute], filter_ids: list[int] | None = None
    ) -> list[Attribute]:
        """
        Filter attributes using provided attribute IDs.

        Args:
            attributes: List of attributes to filter
            filter_ids: Optional list of attribute IDs (ints) to filter by.
                        If None, returns all attributes.
                        If empty list, returns empty list.

        Returns:
            Filtered list of attributes matching the provided IDs, or all attributes
            if filter_ids is None, or empty list if filter_ids is empty.

        """
        if filter_ids is None:
            logger.debug(
                f"No attribute filtering applied, "
                f"using all {len(attributes)} attributes"
            )
            return attributes

        filtered = [attr for attr in attributes if attr.attribute_id in filter_ids]
        logger.debug(
            f"Filtered {len(attributes)} attributes to {len(filtered)} "
            f"using filter_ids: {filter_ids}"
        )
        return filtered

    def _validate_supported_attribute_types(self, selected: list[Attribute]) -> None:
        """
        Validate that selected attributes are supported by extractor.

        Raise if any selected attributes are not supported.

        Interprets self.SUPPORTED_ATTRIBUTE_TYPES=None
        as a sentinel that all attributes are supported.
        """
        if self.SUPPORTED_ATTRIBUTE_TYPES is not None:
            attribute_types = {attribute.output_data_type for attribute in selected}
            unsupported_attribute_types = (
                attribute_types - self.SUPPORTED_ATTRIBUTE_TYPES
            )
            if unsupported_attribute_types:
                msg = (
                    "The following attribute types are not supported"
                    f" {unsupported_attribute_types}"
                )
                raise ValueError(msg)

    def _select_attributes(
        self, attributes: list[Attribute], filter_ids: list[int] | None = None
    ) -> list[Attribute]:
        """
        Filter attributes by ID and require the result to be non-empty.

        Raise when selected attributes include attributes not supported by extractor
        """
        try:
            selected = self._filter_attributes(attributes, filter_ids=filter_ids)
        except (ValueError, TypeError):
            logger.warning(f"Invalid attribute IDs: {filter_ids}. Selecting none.")
            selected = []
        if not selected:
            msg = "No attributes selected for extraction"
            logger.warning(msg)
            raise ValueError(msg)
        self._validate_supported_attribute_types(selected)

        return selected

    @abstractmethod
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
        Extract data from a single document.

        Call with either payload (document text) or md_path (path to markdown file).
        If md_path is provided, the file is read and used as the payload.
        Prompt payloads are not written here; the batch entry point
        extract_from_documents writes them to prompt_outfile when provided.

        Args:
            attributes: List of attributes to extract.
            payload: Document text to extract from. Required if md_path not set.
            md_path: Path to a markdown file to read as payload.
                Required if payload not set.
            context_type: Override config context type; if None, use config default.

        Returns:
            DocumentExtractionResult with annotations, messages, token counts,
            cost, model name, and timestamp.

        Raises:
            ValueError: If no attributes are selected for extraction after filtering.
            ValueError: If neither payload nor md_path provided, or both provided.

        """

    def _save_results(
        self,
        run_output: ExtractionRunOutput,
        output_file: Path,
    ) -> None:
        """
        Serialize an ExtractionRunOutput to JSON and write it to disk.

        Args:
            run_output: The complete extraction run output to persist.
            output_file: Destination file path.

        """
        output_file.write_text(
            run_output.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info(f"Results saved to: {output_file}")
