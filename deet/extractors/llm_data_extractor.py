"""Generalisable data extraction module for LLM-based document analysis."""

import json
from pathlib import Path
from string import Template
from typing import Any, NamedTuple, assert_never, cast

import litellm
from litellm.types.decisions import (
    OpenAIChoiceAnswer,
    OpenAIChoiceOption,
    OpenAIChoiceQuestion,
    OpenAIDecisionResponse,
    OpenAIPredicateAnswer,
    OpenAIPredicateQuestion,
)
from litellm.types.utils import ChatCompletionMessageToolCall, ModelResponse, Usage
from loguru import logger
from pydantic import (
    ValidationError,
)

from deet.data_models.base import (
    AnnotationType,
    Attribute,
    AttributeType,
    BaseLLMResponse,
    DynamicLLMResponseBase,
    GoldStandardAnnotation,
    LLMAnnotationResponse,
    LLMInputSchema,
    LLMResponseSchema,
    attribute_id_from_response_key,
    attribute_response_key,
    build_llm_response_model,
)
from deet.data_models.documents import (
    ContextType,
)
from deet.data_models.extraction import (
    DocumentExtractionResult,
)
from deet.exceptions import ContextTooLongError
from deet.extractors.base_extractor import BaseDataExtractor, DataExtractionConfig
from deet.extractors.llm_errors import translate_llm_error
from deet.settings import (
    DataExtractionSettings,
    DecisionApiType,
    LLMProvider,
    get_settings,
)
from deet.utils.timing import measure_elapsed
from deet.utils.tokenisation import (
    count_tokens,
    estimate_cost_usd,
    reported_call_cost_usd,
    truncate_to_token_limit,
)


def probability_reasoning(probability: float | None) -> str | None:
    """Format a decision probability as an annotation's reasoning, to 4 decimals."""
    return None if probability is None else f"{probability:.4f}"


class DecisionQuestion(NamedTuple):
    """An attribute and the question that asks the decision model about it."""

    attribute: Attribute
    question: OpenAIPredicateQuestion | OpenAIChoiceQuestion


class LLMCallRecord(NamedTuple):
    """Text, messages, and reported usage from one completion call."""

    response_content: str
    messages: list[dict[str, Any]]
    output_tokens: int
    input_tokens: int
    total_cost_usd: float | None
    cached_input_tokens: int


class LLMDataExtractor(BaseDataExtractor):
    """
    Generalisable module for LLM-based data extraction from documents.

    This module provides a flexible interface for extracting structured data
    from documents using LLMs, with support for different context types and
    customizable prompts.
    """

    def __init__(
        self,
        config: DataExtractionConfig,
        settings: DataExtractionSettings | None = None,
        custom_system_prompt_file: Path | None = None,
        *,
        show_litellm_debug_messages: bool = False,
    ) -> None:
        """
        Initialise the data extraction module.

        Args:
            config (DataExtractionConfig): config obj for data extraction run
            settings (DataExtractionSettings | None, optional): provider
                credentials. Defaults to get_settings() when None.
            custom_system_prompt_file (Path | None, optional): path to non-default
                sys prompt file. Defaults to None.
            show_litellm_debug_messages (bool, optional): show verbose litellm logs.
            Defaults to False.

        """
        if settings is None:
            settings = get_settings()
        super().__init__(config, settings)
        self.custom_system_prompt_file = custom_system_prompt_file
        self.model = self.config.litellm_model
        self.llm_api_key, self.api_base = settings.credentials_for(self.config.provider)

        self.decision_model: str | None = None
        self.decision_api_base = self.api_base
        if self.config.decision_model is not None:
            if (
                self.config.provider not in {LLMProvider.AZURE, LLMProvider.AZURE_AI}
                or self.api_base is None
            ):
                error_message = (
                    "decision_model requires the azure or azure_ai provider, got"
                    f" {self.config.provider}"
                )
                raise ValueError(error_message)
            deployment = self.config.decision_model
            match self.config.decision_api_type:
                case DecisionApiType.OPENAI:
                    # Azure mounts the OpenAI-compatible interface at /openai;
                    # litellm has no azure/ decisions config.
                    self.decision_model = f"openai/{deployment}"
                    self.decision_api_base = f"{self.api_base.rstrip('/')}/openai"
                case DecisionApiType.SYSTEM_ONE:
                    self.decision_model = f"azure_ai/{deployment}"

        logger.info(f"Using {self.config.provider} with model: {self.model}")
        if self.config.max_tokens is not None:
            logger.info(f"max_tokens={self.config.max_tokens}")

        if show_litellm_debug_messages:
            litellm._turn_on_debug()  # noqa: SLF001

        if (
            self.custom_system_prompt_file
            and self.custom_system_prompt_file
            != self.config.prompt_config.system_prompt
        ):
            logger.debug("found custom sys prompt. loading...")
            self.config.prompt_config.system_prompt = (
                self.custom_system_prompt_file.read_text()
            )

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
            LiteLLM-reported cost, cached prompt tokens, model name, LLM call
            duration, and timestamp.

        Raises:
            ValueError: If no attributes are selected for extraction after filtering.
            ValueError: If neither payload nor md_path provided, or both provided.

        """
        payload = self._resolve_payload(payload=payload, md_path=md_path)

        selected_attributes = self._select_attributes(attributes, filter_attribute_ids)

        context = self._prepare_context(payload=payload, context_type=context_type)

        return DocumentExtractionResult.combine(
            self._annotate(context=context, attributes=selected_attributes)
        )

    def _write_json_if_path(
        self, data: dict[str, Any] | list[Any], path: Path | None
    ) -> None:
        """
        Write data as JSON to path if path is not None; otherwise no-op.

        Args:
            data: Dict or list to serialize as JSON.
            path: Optional file path; when None, nothing is written.

        """
        if path is not None:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _annotate(
        self, *, context: str, attributes: list[Attribute]
    ) -> list[DocumentExtractionResult]:
        """
        Annotate attributes, routing decision attributes to a decision model.

        Boolean and categorical attributes go to the decision model when one is
        configured; all others go to the completion model.

        Args:
            context: The content of the document from which data should be extracted
            attributes: The attributes defining what should be extracted

        Returns:
            One DocumentExtractionResult per endpoint called: decision attributes
            and others separately when decision routing is on, one completion call
            otherwise.

        """
        if self.decision_model is None:
            return [self._call_completion(context=context, attributes=attributes)]
        decided: list[DecisionQuestion] = []
        others: list[Attribute] = []
        for attribute in attributes:
            question = self._decision_question(attribute)
            if question is None:
                others.append(attribute)
            else:
                decided.append(DecisionQuestion(attribute, question))
        logger.debug(
            f"Routing {len(decided)} attribute(s) to decision model,"
            f" {len(others)} to completion"
        )
        calls: list[DocumentExtractionResult] = []
        if decided:
            calls.append(self._call_decision(context=context, questions=decided))
        if others:
            calls.append(self._call_completion(context=context, attributes=others))
        return calls

    def _call_completion(
        self, *, context: str, attributes: list[Attribute]
    ) -> DocumentExtractionResult:
        """
        Make one completion-API call: build the prompt, request, parse annotations.

        Args:
            context: The content of the document from which data should be extracted
            attributes: The attributes defining what should be extracted

        Returns:
            DocumentExtractionResult for this single call: annotations,
            messages, token counts, model, and call duration.

        """
        system_prompt = str(self.config.prompt_config.system_prompt)
        empty_prompt = self._generate_user_message_json(
            payload="", attributes=attributes
        )
        context = self._enforce_context_limit(
            context, f"{system_prompt} {empty_prompt}", self.model
        )
        prompt = self._generate_user_message_json(
            payload=context, attributes=attributes
        )

        response_model: type[BaseLLMResponse]

        if self.config.dynamic_json_schema:
            response_model = build_llm_response_model(attributes)
        else:
            response_model = LLMResponseSchema

        with measure_elapsed() as llm_timer:
            llm_call = self._call_llm(prompt=prompt, response_model=response_model)

        annotations = self._parse_llm_response(
            response_content=llm_call.response_content,
            response_model=response_model,
            attributes=attributes,
        )

        return DocumentExtractionResult(
            annotations=annotations,
            messages=llm_call.messages,
            input_tokens=llm_call.input_tokens,
            output_tokens=llm_call.output_tokens,
            cached_input_tokens=llm_call.cached_input_tokens,
            model=self.model,
            total_cost_usd=llm_call.total_cost_usd,
            llm_call_seconds=llm_timer.seconds,
        )

    def _decision_instructions(self, attribute: Attribute) -> str:
        """
        Build predicate question text for one attribute.

        Prompts ending in '?' pass through; otherwise the configured
        ``decision_question_template`` frames label and prompt as a question.

        Args:
            attribute: The boolean attribute being asked about.

        Returns:
            Question text to send as the predicate ``instructions``.

        """
        prompt = (attribute.prompt or "").strip()
        if prompt.endswith("?"):
            return prompt
        template = Template(self.config.prompt_config.decision_question_template)
        return template.substitute(
            label=attribute.attribute_label, prompt=prompt
        ).strip()

    def _call_decision(
        self, *, context: str, questions: list[DecisionQuestion]
    ) -> DocumentExtractionResult:
        """
        Make one decisions-API call, with one question per attribute.

        Args:
            context: The content of the document from which data should be extracted
            questions: The attributes to extract, each with its question

        Returns:
            DocumentExtractionResult for this single call: annotations,
            messages, token counts, model, and call duration.

        """
        request_questions = [
            decision.question.model_dump(exclude_none=True) for decision in questions
        ]
        context = self._enforce_context_limit(
            context, json.dumps(request_questions), cast("str", self.decision_model)
        )

        with measure_elapsed() as llm_timer:
            response, messages = self._call_decisions_api(
                context=context, questions=request_questions
            )

        annotations = self._parse_decision_response(
            response=response, questions=questions
        )

        usage = response.usage
        return DocumentExtractionResult(
            annotations=annotations,
            messages=messages,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.input_tokens_details.cached_tokens,
            model=self.decision_model,
            total_cost_usd=reported_call_cost_usd(response),
            llm_call_seconds=llm_timer.seconds,
        )

    def _decision_question(
        self, attribute: Attribute
    ) -> OpenAIPredicateQuestion | OpenAIChoiceQuestion | None:
        """
        Return the decision question for an attribute, if it goes to the decision model.

        Boolean attributes become predicate questions, and categorical attributes
        choice questions over their options.

        Args:
            attribute: The attribute to be extracted

        Returns:
            The question, named by the attribute's response key, or None for
            attributes that can only be extracted by the completion model.

        """
        name = attribute_response_key(attribute.attribute_id)
        match attribute.output_data_type:
            case AttributeType.BOOL:
                return OpenAIPredicateQuestion(
                    type="predicate",
                    name=name,
                    instructions=self._decision_instructions(attribute),
                )
            case AttributeType.CATEGORICAL:
                return OpenAIChoiceQuestion(
                    type="choice",
                    name=name,
                    instructions=attribute.prompt or attribute.attribute_label,
                    choices=[
                        OpenAIChoiceOption(
                            value=option.value, description=option.description
                        )
                        for option in attribute.categorical_options
                    ],
                )
            case (
                AttributeType.STRING
                | AttributeType.INTEGER
                | AttributeType.FLOAT
                | AttributeType.LIST
                | AttributeType.DICT
            ):
                return None
            case _:
                assert_never(attribute.output_data_type)

    def _call_decisions_api(
        self, *, context: str, questions: list[dict[str, Any]]
    ) -> tuple[OpenAIDecisionResponse, list[dict[str, str]]]:
        """
        Send questions about the context to the decision model.

        Args:
            context: The content of the document the questions are about
            questions: The questions to ask, as request JSON

        Returns:
            The decisions response, and the request recorded as a system
            message holding the questions and a user message holding the context.

        """
        try:
            response = litellm.decisions(
                model=self.decision_model,
                api_key=self.llm_api_key,
                api_base=self.decision_api_base,
                input=context,
                questions=questions,
            )
        except Exception as e:
            known_error = translate_llm_error(e, model=cast("str", self.decision_model))
            if known_error is None:
                raise
            raise known_error from e
        if not isinstance(response, OpenAIDecisionResponse):
            msg = (
                "litellm returned an unexpected response type from decisions():"
                f" {type(response)}"
            )
            raise TypeError(msg)

        logger.debug(
            "Decision answers: "
            f"{[(answer.type, answer.name) for answer in response.answers]}"
        )

        messages = [
            {
                "role": "system",
                "content": json.dumps({"decisions_questions": questions}),
            },
            {"role": "user", "content": context},
        ]
        return response, messages

    def _parse_decision_response(
        self, *, response: OpenAIDecisionResponse, questions: list[DecisionQuestion]
    ) -> list[GoldStandardAnnotation]:
        """
        Turn predicate and choice answers into annotations.

        Attributes without an answer (a refusal or a missing answer) get no
        annotation and are reported in a warning, as are answers whose names
        match no attribute.

        Args:
            response: The decisions response to parse
            questions: The attributes asked about, each with its question

        Returns:
            One annotation per usable answer; see ``_decision_annotation``.

        """
        answers: dict[str | None, OpenAIPredicateAnswer | OpenAIChoiceAnswer] = {
            answer.name: answer
            for answer in response.answers
            if isinstance(answer, OpenAIPredicateAnswer | OpenAIChoiceAnswer)
        }

        expected = {
            attribute_response_key(decision.attribute.attribute_id)
            for decision in questions
        }
        unanswered = sorted(expected - answers.keys())
        unexpected = sorted(
            str(answer.name)
            for answer in response.answers
            if answer.name not in expected
        )
        if unanswered:
            logger.warning(
                f"Decision model gave no answer for {len(unanswered)}"
                f" of {len(expected)} attribute(s), skipping them: {unanswered}"
            )
        if unexpected:
            logger.warning(
                f"Decision model returned answers with unexpected names: {unexpected}"
            )

        annotations = []
        for decision in questions:
            answer = answers.get(
                attribute_response_key(decision.attribute.attribute_id)
            )
            if answer is None:
                continue
            annotation = self._decision_annotation(decision, answer)
            if annotation is not None:
                annotations.append(annotation)
        return annotations

    def _decision_annotation(
        self,
        decision: DecisionQuestion,
        answer: OpenAIPredicateAnswer | OpenAIChoiceAnswer,
    ) -> GoldStandardAnnotation | None:
        """
        Turn the answer to one decision question into an annotation.

        A predicate probability is thresholded into a bool. A choice must be one
        of the question's choices. Either way, ``reasoning`` holds the
        probability of the answer, to 4 decimals.

        Args:
            decision: The attribute asked about, with its question
            answer: The model's answer to that question

        Returns:
            The annotation, or None, with a warning, if the answer doesn't fit
            the question or is a choice outside the question's choices.

        """
        attribute, question = decision
        match question:
            case OpenAIPredicateQuestion():
                if isinstance(answer, OpenAIPredicateAnswer):
                    return GoldStandardAnnotation(
                        attribute=attribute,
                        raw_data=answer.probability >= self.config.decision_threshold,
                        annotation_type=AnnotationType.LLM,
                        reasoning=probability_reasoning(answer.probability),
                    )
            case OpenAIChoiceQuestion():
                if isinstance(answer, OpenAIChoiceAnswer):
                    if answer.choice not in {
                        choice.value for choice in question.choices
                    }:
                        logger.warning(
                            f"Decision model chose {answer.choice!r} for attribute"
                            f" {attribute.attribute_id}, which is not one of its"
                            " options, skipping it"
                        )
                        return None
                    probability = {
                        p.value: p.probability for p in answer.probabilities
                    }.get(answer.choice)
                    return GoldStandardAnnotation(
                        attribute=attribute,
                        raw_data=str(answer.choice),
                        annotation_type=AnnotationType.LLM,
                        reasoning=probability_reasoning(probability),
                    )
            case _:
                assert_never(question)

        logger.warning(
            f"Decision model answered the {question.type} question for attribute"
            f" {attribute.attribute_id} with a {answer.type} answer, skipping it"
        )
        return None

    def _generate_user_message_json(
        self,
        payload: str,
        attributes: list[Attribute],
    ) -> str:
        """
        Generate structured JSON input for the LLM user message.

        The payload contains the prepared document context and an array
        `LLMInputSchema` objects, containing the attribute id, prompt and
        target output data type.

        NOTE: If `prompt` field is not populated in incoming data,
        LLMInputSchema will populate from `attribute_label`
        field, or fail.

        Args:
            payload: Prepared document context string.
            attributes: List of Attribute objects to extract.

        Returns:
            JSON string containing `context` and `attributes`.

        """
        logger.debug(f"Generating prompt for {len(attributes)} attributes")
        attributes_payload = []
        for attr in attributes:
            # validate schema & fill prompt if not yet filled
            # Use exclude_none=False to ensure prompt field is included even if None
            attr_dict = attr.model_dump(exclude_none=False)
            llm_input_attr = LLMInputSchema(**attr_dict)
            attributes_payload.append(llm_input_attr.model_dump(exclude_none=True))

        unserialised_prompt = {
            "context": payload,
            "attributes": attributes_payload,
        }

        logger.debug(f"attributes payload: {attributes_payload}")
        prompt_json = json.dumps(unserialised_prompt, ensure_ascii=False)
        logger.debug(f"Generated prompt JSON ({len(prompt_json)} characters)")

        return prompt_json

    def _enforce_context_limit(
        self, context: str, overhead: str, model: str, *, buffer: int = 50
    ) -> str:
        """
        Fit context into `max_context_tokens`-`buffer` considering rest of the request.

        Calculate the number of tokens given by the context and the overhead
        (system prompt, attribute prompts, and anything else sent with the document).

        When the total token count exceeds our budget:
        - If ``truncate_on_overflow`` is False (default), raises
          ContextTooLongError.
        - If ``truncate_on_overflow`` is True, returns a truncated context.
        - If the whole context limit is taken up by overhead, raises ValueError.

        Args:
            context: Document text sent to the model.
            overhead: All other text in the request, counted against the budget.
            model: Model whose tokeniser does the counting.
            buffer: Buffer added to calculated token usage, to absorb differences
                between our count and the provider's, such as JSON escaping.

        Returns:
            The context, truncated when over budget and ``truncate_on_overflow``
            is True.

        Raises:
            ContextTooLongError: When over budget and truncate_on_overflow is
                False.
            ValueError: When truncation is necessary but not possible because
                overhead exceeds budget.

        """
        max_ctx = self.config.max_context_tokens
        if max_ctx is None:
            return context

        budget = max_ctx - buffer
        total_tokens = count_tokens(model, f"{overhead} {context}")
        if total_tokens <= budget:
            return context

        if not self.config.truncate_on_overflow:
            msg = (
                f"Payload ({total_tokens} tokens) exceeds "
                f"max_context_tokens - buffer ({budget} tokens). "
                "Set truncate_on_overflow=True in your config to "
                "automatically truncate, or increase max_context_tokens."
            )
            raise ContextTooLongError(msg)

        overhead_tokens = count_tokens(model, overhead)
        if overhead_tokens >= budget:
            msg = (
                f"The request without the document ({overhead_tokens} tokens)"
                f" plus our buffer ({buffer} tokens)"
                f" leaves no room within max_context_tokens ({max_ctx} tokens)."
                " Increase max_context_tokens, send fewer attributes,"
                " or reduce prompt lengths."
            )
            raise ValueError(msg)
        logger.warning(
            f"Truncated context to fit {max_ctx} "
            "tokens. Edit `max_context_tokens` in your config."
        )
        return truncate_to_token_limit(context, model, budget - overhead_tokens)

    def _call_llm(
        self,
        prompt: str,
        response_model: type[BaseLLMResponse],
    ) -> LLMCallRecord:
        """
        Call the LLM with the given prompt.

        Args:
            prompt: The user prompt (with context and attributes).
            response_model: Dynamic Pydantic model describing the expected
                response; its JSON schema is passed as the structured-output
                schema so the LLM must return one typed entry per attribute.

        Returns:
            Response text, messages, token counts, LiteLLM-reported cost, and
            cached prompt tokens. Cost is None when LiteLLM cannot price the
            call. The pre-call log line remains an estimate and ignores cache.

        """
        system_prompt = self.config.prompt_config.system_prompt
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        logger.debug(f"Model: {self.model}")
        logger.debug(f"Temperature: {self.config.temperature}")
        logger.debug(f" sys message: {messages[0]['content'][:1000]}")
        logger.debug(f" user message: {messages[1]['content'][:1000]}")

        messages_text = " ".join(str(m.get("content", "")) for m in messages)
        input_tokens = count_tokens(self.model, messages_text)
        prompt_cost, _ = estimate_cost_usd(
            self.model,
            prompt_tokens=input_tokens,
            completion_tokens=0,
        )
        if prompt_cost is not None:
            logger.info(
                "Estimated input cost before the call (ignores prompt cache): "
                f"${prompt_cost:.6f} USD ({input_tokens} tokens)"
            )

        completion_kwargs = {
            "model": self.model,
            "api_key": self.llm_api_key,
            "api_base": self.api_base,
            "messages": messages,
            "temperature": self.config.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "llm_annotation_response",
                    "schema": response_model.model_json_schema(),
                    "strict": True,
                },
            },
            "max_tokens": self.config.max_tokens,
            # Not ``num_retries``: that routes through litellm's tenacity-based
            # retry helper, which is not installed and would mask the error.
            "max_retries": self.config.max_retries,
        }

        # Add provider-specific parameters for context window handling
        # Note: Different parameters control context windows across providers:
        # - max_tokens: Maximum output length; LiteLLM maps provider-specific names.
        # - max_context_tokens (config): Application-level input budget, enforced
        #   via truncation in _enforce_context_limit()
        # - num_ctx (Ollama-only): Sets the model's total context window size.
        #   Passed to Ollama via LiteLLM kwargs to allow tuning the model's
        #   available context, separate from our input truncation budget.
        if self.config.provider == LLMProvider.OLLAMA:
            completion_kwargs["num_ctx"] = self.config.max_context_tokens

        try:
            response = cast("ModelResponse", litellm.completion(**completion_kwargs))
        except Exception as e:
            known_error = translate_llm_error(e, model=self.model)
            if known_error is None:
                raise
            raise known_error from e

        msg = response.choices[0].message

        if msg.content is not None:
            response_content = msg.content
        elif msg.tool_calls:
            call = msg.tool_calls[0]
            if not isinstance(call, ChatCompletionMessageToolCall):
                error = "LiteLLM returned an unsupported tool call type"
                raise ValueError(error)
            response_content = call.function.arguments
        else:
            error = "LiteLLM returned neither message content nor tool calls"
            raise ValueError(error)
        logger.debug(f"raw response: {response_content}")

        input_tokens = 0
        output_tokens = 0
        cached_input_tokens = 0
        # Litellm declares Usage at runtime, so we need to cast this to a Usage object
        usage = cast("Usage | None", getattr(response, "usage", None))
        if usage is not None:
            input_tokens = usage.prompt_tokens or 0
            output_tokens = usage.completion_tokens or 0
            details = usage.prompt_tokens_details
            if details is not None:
                cached_input_tokens = details.cached_tokens or 0

        return LLMCallRecord(
            response_content=response_content,
            messages=messages,
            output_tokens=output_tokens,
            input_tokens=input_tokens,
            total_cost_usd=reported_call_cost_usd(response),
            cached_input_tokens=cached_input_tokens,
        )

    def _create_gold_standard_annotation(
        self, llm_annotation_response: LLMAnnotationResponse, attribute: Attribute
    ) -> GoldStandardAnnotation:
        """Create GoldStandardAnnotation from LLMAnnotationResponse."""
        additional_text = (
            llm_annotation_response.additional_text
            if self.config.include_additional_text
            else None
        )
        reasoning = (
            llm_annotation_response.reasoning if self.config.include_reasoning else None
        )
        return GoldStandardAnnotation(
            attribute=attribute,
            raw_data=llm_annotation_response.output_data,
            annotation_type=AnnotationType.LLM,
            additional_text=additional_text,
            reasoning=reasoning,
        )

    def _parse_static_llm_response_annotations(
        self,
        validated_response: LLMResponseSchema,
        attributes_by_id: dict[int, Attribute],
    ) -> list[GoldStandardAnnotation]:
        """Convert each response from a list of responses into an annotation."""
        logger.debug(
            f"Parsing LLM response with {len(validated_response.annotations)} "
            f"attribute responses"
        )
        annotations: list[GoldStandardAnnotation] = []
        for llm_annotation in validated_response.annotations:
            attribute = attributes_by_id.get(llm_annotation.attribute_id)
            if attribute is None:
                logger.warning(
                    f"No attribute found for ID: {llm_annotation.attribute_id}"
                )
                continue

            annotations.append(
                self._create_gold_standard_annotation(llm_annotation, attribute)
            )

        return annotations

    def _parse_dynamic_llm_response_annotations(
        self,
        response_model: type[DynamicLLMResponseBase],
        validated_response: DynamicLLMResponseBase,
        attributes_by_id: dict[int, Attribute],
    ) -> list[GoldStandardAnnotation]:
        """Convert each field of a Dynamic response model into an annotation."""
        logger.debug(
            f"Parsing LLM response with {len(response_model.model_fields)} "
            f"attribute responses"
        )
        annotations = []
        for (
            field_name,
            attribute_response,
        ) in validated_response.iter_attribute_responses():
            attribute_id = attribute_id_from_response_key(field_name)
            attribute = attributes_by_id.get(attribute_id)
            if attribute is None:
                msg = (
                    f"No attribute found for ID: {attribute_id}. "
                    "The dynamic response model and attribute list are out of sync."
                )
                raise ValueError(msg)

            annotations.append(
                self._create_gold_standard_annotation(attribute_response, attribute)
            )
            logger.debug(
                f"Created annotation for attribute {attribute.attribute_id}: "
                f"output_data={attribute_response.output_data}"
            )

        logger.debug(f"Successfully parsed {len(annotations)} annotations")
        return annotations

    def _parse_llm_response(
        self,
        response_content: str,
        response_model: type[BaseLLMResponse],
        attributes: list[Attribute],
    ) -> list[GoldStandardAnnotation]:
        """
        Parse and validate LLM response against the dynamic response schema.

        The response is validated against ``response_model`` (built from the
        selected attributes), which guarantees one correctly typed entry per
        attribute. Each ``attribute_<id>`` field is then mapped back to its
        full Attribute and converted to a GoldStandardAnnotation.

        Args:
            response_content: Raw JSON string response from LLM.
            response_model: Dynamic model the response was requested against.
            attributes: List of attributes to resolve ids against.

        Returns:
            List of GoldStandardAnnotation objects.

        Raises:
            ValidationError: If response fails schema validation (e.g. a missing
                attribute, an extra attribute, or a mistyped ``output_data``).
            ValueError: If JSON parsing fails.

        """
        try:
            validated_response = response_model.model_validate_json(response_content)
        except ValidationError as ve:
            logger.error(f"LLM response failed schema validation: {ve}")
            logger.debug(f"Response content: {response_content}")
            raise
        except json.JSONDecodeError as je:
            error_msg = f"Invalid JSON in LLM response: {je}"
            logger.error(f"Failed to parse LLM response as JSON: {je}")
            raise ValueError(error_msg) from je

        attributes_by_id = {attr.attribute_id: attr for attr in attributes}

        if self.config.dynamic_json_schema:
            dynamic_model = cast("type[DynamicLLMResponseBase]", response_model)
            dynamic_response = cast("DynamicLLMResponseBase", validated_response)
            return self._parse_dynamic_llm_response_annotations(
                response_model=dynamic_model,
                validated_response=dynamic_response,
                attributes_by_id=attributes_by_id,
            )

        static_response = cast("LLMResponseSchema", validated_response)
        return self._parse_static_llm_response_annotations(
            validated_response=static_response, attributes_by_id=attributes_by_id
        )
