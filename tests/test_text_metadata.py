import pytest

from app.text_processor import _extract_page_metadata


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Report SYN-A-002", "SYN-A-002"),
        ("Report ID: R-101", "R-101"),
        ("Report No. 42", "42"),
        ("Reg. no.: 1015", "1015"),
        ("Reg. no.\n: 1015", "1015"),
        ("Registration number # AB12", "AB12"),
        ("Accession no: ACC-7781", "ACC-7781"),
        # Not IDs: words after the keyword, or keywords inside longer words.
        ("SYNTHETIC DEMO REPORT - fictional data", ""),
        ("Reported on: 28/10/2024 06:04 PM", ""),
        ("~~~ End of report ~~~", ""),
        ("Reg. no.", ""),
        ("Regular follow-up advised", ""),
    ],
)
def test_report_id_extraction(text, expected):
    assert _extract_page_metadata(text)["report_id"] == expected


def test_sample_report_metadata():
    import pymupdf

    text = pymupdf.open("sample_documents/hemoglobin-report-format.pdf")[0].get_text()
    assert _extract_page_metadata(text) == {"report_id": "1015", "report_date": "28/10/2024"}
