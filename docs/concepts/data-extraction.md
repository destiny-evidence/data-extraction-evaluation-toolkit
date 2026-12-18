# Data Extraction

The following section sets out the core components of how data extraction
is conceptualised in `deet`

## Documents

Documents are the individual units of text from which we extract data.
`deet` is designed to extract data from scientific papers,
but in principle any text can be represented as a document
(Using the CLI, this is currently limited to any pdf, or any scientific paper with an abstract).

In our data model [deet.data_models.documents.Document](../reference/api.md#deet.data_models.documents.Document),
documents must have a numeric ID, and a name.
Since we are often dealing with messy pdfs that have to be parsed,
the content field `parsed_document` is used to store the results of document parsing in text form.

Thus

```python
from deet.data_models.documents import Document, ParsedOutput

documents = [
    Document(
        id=12345678,
        name="document_1",
        parsed_document = ParsedOutput(
            text="Document 1 content",
            parser="unknown"
        )
    ),
    Document(
        id=87654321,
        name="document_2",
        parsed_document = ParsedOutput(
            text="Document 2 content",
            parser="unknown"
        )
    )
]
```

represent a minimal set of documents which could be passed to the data extractor.

## Attributes

Attributes represent the concepts we want to extract from documents, such as effect sizes, study characteristics, or any other labels applied to the documents on the basis of their content.
Each attribute must have an `attribute_label` and an `attribute_id` to identify it.
To be used for data extraction, each attribute should have a `prompt` defined.

Finally, attributes must have one of the following [`deet.data_models.base.AttributeType`](../reference/api.md#deet.data_models.base.AttributeType)s

### bool

Boolean attributes are used to represent any attribute that can be either True or False.
This could be, for example, whether a study is eligible for a systematic review (e.g. screening),
or whether a study has a particular characteristic, or can be categorised with a particular element of a taxonomy.
The following represent valid boolean attributes:

```python
from deet.data_models.base import Attribute, AttributeType

attributes = [
    Attribute(
        attribute_id=123,
        attribute_label="relevant",
        prompt="Does the article discuss the effects of climate change on human health?",
        output_data_type=AttributeType.BOOL
    ),
    Attribute(
        attribute_id=321,
        attribute_label="RCT",
        prompt="Is the article a randomised control trial?",
        output_data_type=AttributeType.BOOL
    )
]
```

### string

String attributes describe data extraction elements that can be represented as texts. For example, a string attribute could be used to extract the location of a study.

Default evaluation uses exact-match `accuracy` on string `output_data`, plus
`edit_distance_match_rate` for near matches; see
[Evaluation](evaluation.md#metrics-by-attribute-type).

### categorical

Categorical attributes describe data extraction elements where exactly one of a fixed set of options applies.
For example, the design of a study could be one of `RCT`, `Cohort` or `Case-control`.
If a document might not report the answer, include an option for that too, such as `Not reported`.
If several options can apply at once, such as the outcomes a study measures, use one bool attribute per option instead.

Each option has a `value` and an optional `description`.
The value is what the LLM answers, and what gold-standard data is compared with, so write it exactly as it appears in your gold-standard data, including case.
The description explains what the option means.
A categorical attribute needs at least two options, and their values must all be different.

```python
from deet.data_models.base import Attribute, AttributeType, CategoricalOption

study_design = Attribute(
    attribute_id=456,
    attribute_label="Study design",
    prompt="What was the design of the study?",
    output_data_type=AttributeType.CATEGORICAL,
    options=[
        CategoricalOption(
            value="RCT", description="Participants were randomly allocated to arms"
        ),
        CategoricalOption(value="Cohort"),
        CategoricalOption(value="Not reported"),
    ],
)
```

The LLM is shown the options and their descriptions, and its answer is restricted to the option values.

#### Declaring a categorical attribute in the prompt definitions file

In your project's `prompts/prompt_definitions.csv`, change the attribute's `output_data_type` to `categorical` on its existing row.
Then give it one row per option, with the option's value in the `option` column and, if you like, a description in `option_description`.
The attribute's existing row can hold its first option.
On the rows you add, repeat the `attribute_id` and leave `prompt` and `output_data_type` blank:

| attribute_id | prompt | output_data_type | option | option_description |
|---|---|---|---|---|
| 456 | What was the design of the study? | categorical | RCT | Participants were randomly allocated to arms |
| 456 | | | Cohort | |
| 456 | | | Not reported | |

An attribute's rows don't need to be next to each other.
Options on an attribute that isn't categorical are ignored, with a warning, so you can switch an attribute between `categorical` and another type without deleting its options.

Default evaluation uses exact-match `accuracy`, plus `f1_macro`, which scores each option separately and averages them, so a rarely chosen option counts as much as a common one; see
[Evaluation](evaluation.md#metrics-by-attribute-type).

### float

Float attributes describe any type of numeric data extraction elements, such as the average age of study participants, or the effect size or standard error.

Default evaluation uses exact-match `accuracy`, plus magnitude-of-error metrics
(MAE / MAPE); see [Evaluation](evaluation.md#metrics-by-attribute-type).

### integer

Integer attributes describe the subset of numeric data extraction elements that can be represented by whole numbers, and whole numbers only, for example, the number of participants in a trial, or the year in which a trial was carried out.

As with floats, default evaluation uses exact-match `accuracy`, plus MAE / MAPE;
see [Evaluation](evaluation.md#metrics-by-attribute-type).

### list

Lists describe data extraction elements that have 0, 1, or more elements. For example, the prompt "extract all of the health outcomes described in the study" could be represented as a list

!!! Warning "Not fully supported"
    List attributes are not covered by currently implemented standard evaluation metrics

### dict

dict (dictionary) attributes describe anything that can be represented by key value pairs. This could be used, for example to extract and parse tables from a study:

```python
table_dictionary = {
    "effect_size": 0.1,
    "standard error": 0.02,
    "intervention name": "Paracetemol"
}
```

!!! Warning "Not fully supported"
    dict attributes are not reliably parsed from EppiJson, and are not covered by currently implemented standard evaluation metrics.

## Annotations

Annotations describe the value (either according to the gold standard, or as predicted by an LLM) of an attribute for a document. Thus

```python
from deet.data_models.base import (
    AnnotationType,
    Attribute,
    AttributeType,
    GoldStandardAnnotation,
)

attribute_relevance = Attribute(
    attribute_id=123,
    attribute_label="relevant",
    prompt="Does the article discuss the effects of climate change on human health?",
    output_data_type=AttributeType.BOOL,
)

annotation = GoldStandardAnnotation(
    attribute=attribute_relevance,
    raw_data=True,
    annotation_type=AnnotationType.HUMAN,
)
```

represents a decision by a human that a document was relevant, according to the attribute with id=123.

## Annotated documents

Human or LLM annotations are attached to a document through a
[´deet.data_models.documents.GoldStandardAnnotatedDocument`](../reference/api.md#deet.data_models.documents.GoldStandardAnnotatedDocument). Thus

```python
from deet.data_models.documents import GoldStandardAnnotatedDocument

document = Document(
    id=12345678,
    name="document 1",
    ...
)

gold_standard_document = GoldStandardAnnotatedDocument(
    document = document,
    annotations = [annotation]
)
```

represents the fact that the document named "document 1" had been labelled as relevant by a human.

## Extraction methods

Once we have documents and attributes, `deet` needs to work out the value of
each attribute for each document. How it does this is controlled by the `method`
field on [`deet.extractors.base_extractor.DataExtractionConfig`](../reference/api.md#deet.extractors.base_extractor.DataExtractionConfig),
which takes one of the [`deet.extractors.base_extractor.ExtractionMethod`](../reference/api.md#deet.extractors.base_extractor.ExtractionMethod)s.
The method we choose also changes how an attribute's `prompt` is interpreted.

### LLM (default)

The default method sends the document context and the list of attributes to an
LLM, and asks it to return a structured answer for every attribute. Here the
`prompt` is a question or instruction written in natural language, for example
"Does the article discuss the effects of climate change on human health?".
When using the LLM extractor, the LLM model is
configured with the `provider` and `model` fields.

### Top-down vocabulary descent

The default LLM extractor makes a single call to an LLM, providing the document
and definitions of all selected attributes. Where we have large vocabularies of
nested concepts to extract, this may not be optimal.

The top-down vocabulary descent method uses the hierarchical structure of a taxonomy,
and starts by extracting all of the top-level concepts (those with no parents).
For each of those concepts which are found to apply to a document, the top-down
extractor then prompts for all of that concept's child concepts,
and so on, for each further child concept that is found to apply to a document.
This method reduces the number of attributes prompted for in one call,
which may improve performance.

```yaml
method: hierarchical_top_down
vocabulary_path: <PATH TO YOUR VOCABULARY TTL FILE>
vocabulary_mapping_path: <PATH TO MAPPING FILE>
```

See [Vocabularies and taxonomies](vocabulary.md) for how to prepare the
vocabulary and mapping files, with a worked example.

### Decision-model routing for boolean and categorical attributes

Both LLM methods can send boolean and categorical attributes to a decision model (otherwise known as a [system-one model](https://typesafe.ai/blog/introducing-system-one-models-and-jev)),
an endpoint that answers yes/no and multiple-choice questions about a document and returns probabilities with its answers.
These models are cheaper and faster, and are optimised for classification tasks.

Where decision models are used, all other attribute types keep going to the chat-completion model.
Setting the [`decision_model` field](../reference/api.md#deet.extractors.base_extractor.DataExtractionConfig)
enables decision models for every extraction call.
A mixed attribute set therefore makes two calls, one per endpoint, and the results are merged into one extraction result.

Currently, the decision model must be an Azure deployment.
`decision_model` is the deployment name as served by the same resource that hosts the completion model, and `provider` must be `azure_ai` or `azure`.
The `decision_api_type` field selects which Azure decisions endpoint the deployment is served from:

- `openai` (default): Azure's OpenAI-compatible route at `api_base` + `/openai`.
  Serves OpenAI-family deployments.
- `system_one`: Microsoft's systemone endpoint.
  Serves Microsoft's own decision models, such as `Microsoft-Decision-1`.

The following config snippet would send boolean and categorical attributes to the decision endpoint using gpt-6-luna,
and all other attributes to the completions endpoint using gpt-6-sol.
Note that not all models support the decisions endpoint.

```yaml
provider: azure_ai
model: gpt-6-sol
decision_model: gpt-6-luna
decision_api_type: openai  # or system_one
decision_threshold: 0.5
```

When using a decision model, each boolean attribute becomes one predicate question.
The model answers with a probability that the attribute applies, and the annotation is `True` when that probability is at least `decision_threshold` (0.5 by default).
The raw probability is written to the annotation's `reasoning` as a 4-decimal number, so it is visible in the `llm_reasoning` column of experiment output without re-running extraction.

Each categorical attribute becomes one choice question: its prompt, sent as written, with its options and their descriptions.
The annotation is the option the model chooses, and that option's probability is written to `reasoning` in the same way.

The model may refuse a question rather than answer it.
A refused attribute gets no annotation and is reported in a warning, and top-down descent treats this like a `False` answer: it does not descend into that branch.

The `decision_question_template` field controls how boolean attribute prompts are framed as questions.
Prompts ending in `?` are sent unchanged; other prompts are wrapped by the template, which by default renders as "Does this document concern $label? $prompt".
Passing bare definitions rather than questions often results in refusals rather than answers.

Set the template to `$prompt` to send all prompts as written.
The template may use only `$label` and `$prompt`, with a literal `$` written as `$$`; other templates are rejected when the config is loaded.

!!! Note "Configuration only"
    The decision fields are currently not offered in the interactive configuration wizard.
    Set them in the YAML config file.

### Keyword

The keyword method does no LLM call at all: it simply checks whether the words we
are looking for appear in the document. Here the `prompt` is not a question but a
list of keyphrases, separated by semicolons (`;`). An attribute is marked `True`
if any of its phrases appears in the document, and matching is case-insensitive.
Thus

```python
Attribute(
    attribute_id=123,
    attribute_label="relevant",
    prompt="climate change;global warming;greenhouse gas",
    output_data_type=AttributeType.BOOL,
)
```

marks a document as relevant if it mentions any of those three phrases. The keyword method only supports boolean attributes such as screening or categorisation.

### Semantic

The semantic method works like the keyword method, but matches on meaning rather
than exact strings. We split the document into sentences and use a
sentence-transformer model to compare each of the attribute's phrases against
each sentence. An attribute is marked True if the highest similarity between
any phrase and any sentence is at least semantic_similarity_threshold (0.5 by
default).

As with the keyword method, the prompt is a semicolon-separated list of phrases,
and only True matches are produced. For this method the model field must name
a [sentence-transformer model](https://www.sbert.net/docs/sentence_transformer/pretrained_models.html) rather than an LLM:

```yaml
method: semantic
model: sentence-transformers/all-MiniLM-L6-v2
semantic_similarity_threshold: 0.5
```

!!! Note "Tuning the threshold"
    Short phrases compared against whole sentences rarely score very highly, so
    the right threshold depends on the model and documents. If the semantic
    method returns False for everything, try lowering
    semantic_similarity_threshold.
