import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
from destiny_sdk.references import ReferenceFileInput
from loguru import logger
from pydantic import SecretStr
from vcr.request import Request

from deet.data_models.base import AnnotationType, Attribute, AttributeType
from deet.data_models.eppi import (
    EppiAttribute,
    EppiAttributeSelectionType,
    EppiDocument,
    EppiGoldStandardAnnotatedDocument,
    EppiGoldStandardAnnotation,
    EppiRawData,
)
from deet.data_models.processed_gold_standard_annotations import (
    ProcessedEppiAnnotationData,
)
from deet.processors.converter_register import SupportedImportFormat
from deet.processors.parser import ParsedOutput
from deet.settings import get_settings

logger.enable("deet")

try:
    from aiohttp.streams import AsyncStreamReaderMixin  # type: ignore[attr-defined]
except ImportError:
    import aiohttp.streams

    class AsyncStreamReaderMixin:  # type: ignore[no-redef]
        """Compatibility shim for aiohttp 3.9+ which removed this class."""

    aiohttp.streams.AsyncStreamReaderMixin = AsyncStreamReaderMixin  # type: ignore[attr-defined]


@pytest.fixture
def make_attr():
    """Return a factory that builds Attributes by id, prompt and type."""

    def _make(
        attribute_id: int,
        prompt: str | None = None,
        output_data_type: AttributeType = AttributeType.BOOL,
    ) -> Attribute:
        return Attribute(
            attribute_id=attribute_id,
            attribute_label=f"Attribute {attribute_id}",
            output_data_type=output_data_type,
            prompt=prompt,
        )

    return _make


@pytest.fixture
def valid_parsed_pdf():
    with Path.open("tests/test_files/output/test_file_for_parser.md") as infile:
        return infile.read().lower()


@pytest.fixture
def valid_parsed_epub():
    with Path.open("tests/test_files/output/conrad-epub-parsed.md") as infile:
        return infile.read()


@pytest.fixture
def valid_parsed_html():
    with Path.open("tests/test_files/output/conrad-html-parsed.md") as infile:
        return infile.read()


@pytest.fixture
def mock_check_language(monkeypatch):
    """Stub the language checker."""
    monkeypatch.setattr(
        "deet.utils.assess_text_quality.check_language",
        lambda txt, lang=None, threshold=0.2: txt.strip() != "not english",  # noqa: ARG005
    )


@pytest.fixture
def mock_pdfminerparser_parse(monkeypatch):
    """Stub PdfminerParser.parse to avoid actual PDF parsing."""

    def _stub_parse(
        cls,
        input_,
        *,
        return_metadata: bool = False,
        return_images: bool = False,
        **kwargs,
    ) -> ParsedOutput:
        return ParsedOutput(text="dummy pdfminer text", parser_library="pdfminer")

    monkeypatch.setattr(
        "deet.processors.parser.PdfminerParser.parse",
        classmethod(_stub_parse),
    )


@pytest.fixture
def sample_eppi_data() -> dict:
    """Sample EPPI-style data structure as a dict."""
    return {
        "CodeSets": [
            {
                "SetName": "Arms",
                "SetId": 105797,
                "Attributes": {
                    "AttributesList": [
                        {
                            "AttributeId": 5730447,
                            "AttributeName": "Arm name",
                            "AttributeType": "Selectable (show checkbox)",
                        }
                    ]
                },
            },
            {
                "SetName": "New Prioritised Codeset",
                "SetId": 111925,
                "Attributes": {
                    "AttributesList": [
                        {
                            "AttributeId": 6080465,
                            "AttributeName": "Population",
                            "AttributeType": "Selectable (show checkbox)",
                            "Attributes": {
                                "AttributesList": [
                                    {
                                        "AttributeId": 6080480,
                                        "AttributeName": "Aggregate age",
                                        "AttributeType": "Selectable (show checkbox)",
                                    },
                                    {
                                        "AttributeId": 6080481,
                                        "AttributeName": "Mean age",
                                        "AttributeType": "Selectable (show checkbox)",
                                    },
                                ]
                            },
                        },
                        {
                            "AttributeId": 6080466,
                            "AttributeName": "Setting",
                            "AttributeType": "Selectable (show checkbox)",
                        },
                    ]
                },
            },
        ],
        "References": [
            {
                "ItemId": 28856292,
                "Title": "A title",
                "ShortTitle": "Smith (2014)",
                "Year": "2014",
                "Abstract": "Lorem ipsum",
                "Authors": "Smith;",
                "Codes": [
                    {
                        "AttributeId": 5730447,
                        "AdditionalText": "Dolor si amet...",
                        "ItemAttributeFullTextDetails": [
                            {
                                "ItemDocumentId": 423106,
                                "TextFrom": 0,
                                "TextTo": 0,
                                "Text": 'Page 1:\n[¬s]"Dolor si amet...[¬e]"',
                                "IsFromPDF": True,
                                "DocTitle": "Smith (2014).pdf",
                                "ItemArm": "",
                            }
                        ],
                        "ArmId": 3,
                        "ArmTitle": "Lorem ipsum",
                    },
                    {
                        "AttributeId": 6080466,
                        "AdditionalText": "1",
                        "ItemAttributeFullTextDetails": [],
                        "ArmId": 0,
                        "ArmTitle": "",
                    },
                    {
                        "AttributeId": 123,
                        "AdditionalText": "1",
                        "ItemAttributeFullTextDetails": [],
                        "ArmId": 0,
                        "ArmTitle": "",
                    },
                ],
            }
        ],
    }


@pytest.fixture
def sample_eppi_data_duplicated_annotations(sample_eppi_data):
    duplicated = deepcopy(sample_eppi_data)
    for ref in duplicated["References"]:
        ref["Codes"] += ref["Codes"]

    return duplicated


@pytest.fixture
def processed_data():
    """Create ProcessedEppiAnnotationData with test attributes."""
    attr1 = EppiAttribute(  # type: ignore[call-arg]
        attribute_id=1,
        attribute_label="Attribute 1",
        output_data_type=AttributeType.BOOL,
        attribute_type=EppiAttributeSelectionType.INTERVENTION,
    )
    attr2 = EppiAttribute(  # type: ignore[call-arg]
        attribute_id=2,
        attribute_label="Attribute 2",
        output_data_type=AttributeType.BOOL,
        attribute_type=EppiAttributeSelectionType.INTERVENTION,
    )
    attr3 = EppiAttribute(  # type: ignore[call-arg]
        attribute_id=3,
        attribute_label="Attribute 3",
        output_data_type=AttributeType.BOOL,
        attribute_type=EppiAttributeSelectionType.INTERVENTION,
    )
    doc1 = EppiDocument(
        name="Doc 1", citation=ReferenceFileInput(), document_id=12345678
    )
    doc2 = EppiDocument(
        name="Doc 2", citation=ReferenceFileInput(), document_id=87654321
    )
    annotated_doc_1 = EppiGoldStandardAnnotatedDocument(document=doc1, annotations=[])
    annotation_1 = EppiGoldStandardAnnotation(
        attribute=attr1, output_data=True, annotation_type=AnnotationType.HUMAN
    )
    annotated_doc_2 = EppiGoldStandardAnnotatedDocument(
        document=doc2, annotations=[annotation_1]
    )
    return ProcessedEppiAnnotationData(
        attributes=[attr1, attr2, attr3],
        documents=[doc1, doc2],
        annotations=[annotation_1],
        annotated_documents=[annotated_doc_1, annotated_doc_2],
        attribute_id_to_label={1: "Attribute 1", 2: "Attribute 2", 3: "Attribute 3"},
        raw_data=EppiRawData(),
    )


@pytest.fixture
def valid_project_data(tmp_path, sample_eppi_data):
    # Create a real dummy file so Pydantic's FilePath is happy
    data_file = tmp_path / "data.json"
    data_file.write_text(json.dumps(sample_eppi_data))

    return {
        "name": "TestProject",
        "gold_standard_data_path": data_file,
        "gold_standard_data_format": SupportedImportFormat.EPPI_JSON,
        "environment_file": "project",
        "pdf_dir": tmp_path,  # A real directory
    }


def scrub_response_secrets(response: dict[str, Any]):
    """Scrub secrets from the response body before VCR saves it."""
    settings = get_settings()

    clean_secrets = [
        val.get_secret_value()
        for _, val in settings
        if isinstance(val, SecretStr)
        and val.get_secret_value()
        and len(val.get_secret_value()) > 4
    ]

    body_data = response["body"]["string"]

    is_bytes = isinstance(body_data, bytes)
    body_str = body_data.decode("utf-8") if is_bytes else body_data

    for secret in clean_secrets:
        body_str = body_str.replace(secret, "DUMMY_SECRET")

    response["body"]["string"] = body_str.encode("utf-8") if is_bytes else body_str

    if "headers" in response:
        headers = response["headers"]
        for key, values in headers.items():
            scrubbed = []
            for raw in values:
                scrubbed_v = raw
                for secret in clean_secrets:
                    scrubbed_v = scrubbed_v.replace(secret, "DUMMY_SECRET")
                scrubbed.append(scrubbed_v)
            headers[key] = scrubbed
        for k in list(headers.keys()):
            if k.lower() == "content-length":
                actual_len = len(response["body"]["string"])
                headers[k] = [str(actual_len)]

    return response


def scrub_request_uri(request: Request) -> Request:
    """Remove secrets from uri."""
    settings = get_settings()

    clean_secrets = [
        val.get_secret_value()
        for _, val in settings
        if isinstance(val, SecretStr)
        and val.get_secret_value()
        and len(val.get_secret_value()) > 4
    ]

    for secret in clean_secrets:
        if secret.lower() in request.uri.lower():
            request.uri = "https://dummy.secret/"

    for key, value in request.headers.items():
        scrubbed = value
        for secret in clean_secrets:
            hostname = urlparse(secret).hostname
            if hostname:
                scrubbed = scrubbed.replace(hostname, "DUMMY_SECRET")
            scrubbed = scrubbed.replace(secret, "DUMMY_SECRET")
        request.headers[key] = scrubbed

    return request


@pytest.fixture(scope="module")
def vcr_config():
    """Configure vcr to focus on llm calls and scrub secrets."""
    base_cassette_path = Path(__file__).parent / "integration" / "cassettes"

    return {
        "ignore_hosts": ["raw.githubusercontent.com"],
        "decode_compressed_response": True,
        "match_on": ["method", "uri"],
        "filter_headers": ["authorization", "api-key", "x-api-key"],
        "before_record_request": scrub_request_uri,
        "before_record_response": scrub_response_secrets,
        "cassette_dir": str(base_cassette_path),
    }
