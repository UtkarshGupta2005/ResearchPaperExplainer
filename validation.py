import re
import pymupdf
from fastapi import HTTPException
from config import MAX_PDF_PAGES

CITE_RE = re.compile(r"\bpp?\.\s*(\d[\d\s,&–—\-]*(?:and\s*\d[\d\s,&–—\-]*)*)|\bpages?\s+(\d[\d\s,&–—\-]*(?:and\s*\d[\d\s,&–—\-]*)*)", re.I)
def cited_pages(answer: str) -> set:
    pages = set()
    for m in CITE_RE.finditer(answer):
        for part in re.split(r"[,&]|\band\b", m.group(1) or m.group(2)):
            nums = [int(n) for n in re.findall(r"\d+", part)]
            if len(nums) == 2 and "-" in part.replace("–", "-").replace("—", "-") and 0 < nums[1] - nums[0] <= 50:
                pages.update(range(nums[0], nums[1] + 1))
            else:
                pages.update(nums)
    return pages


def validate_citations(answer: str, docs) -> dict:
    """Checks that every cited page is one that was actually put in the prompt.
    That catches invented page numbers; it does NOT show the page supports the claim."""
    allowed = {int(d.metadata["page_label"]) for d in docs if str(d.metadata.get("page_label", "")).isdigit()}
    cited = cited_pages(answer)
    return {
        "cited": sorted(cited), 
        "unsupported": sorted(cited - allowed), 
        "has_citation": bool(cited),
        "numeric_warnings": validate_numeric_citations(answer, docs)
    }

NUMBER_RE = re.compile(
    r"(?<![\w.])"
    r"[-+−]?\d+(?:,\d{3})*"
    r"(?:\.\d+)?"
    r"(?:[eE][-+−]?\d+)?%?"
    r"(?!\w)"
)

PAGE_CITATION_RE = re.compile(r"\(\s*p\.\s*(\d+)\s*\)",re.I)


def normalize_number(value: str):
    return (value.replace(",", "").replace("−", "-").lower())

def validate_numeric_citations(answer: str, docs):

    evidence = {}

    for doc in docs:

        page = int(doc.metadata["page_label"])

        text = re.sub(
            r"^\[Section:.*?\]\s*",
            "",
            doc.page_content
        )

        numbers = {
            normalize_number(n)
            for n in NUMBER_RE.findall(text)
        }

        evidence.setdefault(page, set()).update(numbers)

    suspicious = []

    sentences = re.split(r"(?<!\bp\.)(?<=[.!?])\s+|\n+",answer,flags=re.I)

    for sentence in sentences:

        pages = {int(p) for p in PAGE_CITATION_RE.findall(sentence)}

        if not pages:
            continue

        claim = PAGE_CITATION_RE.sub("", sentence)

        numbers = {
            normalize_number(n)
            for n in NUMBER_RE.findall(claim)
        }

        available = set()

        for page in pages:
            available.update(evidence.get(page, set()))

        missing = numbers - available

        if missing:

            suspicious.append({
                "claim": sentence,
                "pages": sorted(pages),
                "unmatched_numbers": sorted(missing)
            })

    return suspicious

PDF_MIME_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}


def validate_pdf(content: bytes) -> int:
    """Signature, structure, encryption and page-count checks. Returns the page count."""
    if b"%PDF-" not in content[:1024]:
        raise HTTPException(400, "File does not look like a PDF (missing %PDF header).")
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception:
        raise HTTPException(400, "PDF is malformed or unreadable.")
    try:
        if doc.needs_pass:
            raise HTTPException(400, "Password-protected PDFs are not supported.")
        pages = doc.page_count
    finally:
        doc.close()
    if pages < 1:
        raise HTTPException(400, "PDF has no pages.")
    if pages > MAX_PDF_PAGES:
        raise HTTPException(413, f"PDF has {pages} pages; the limit is {MAX_PDF_PAGES}.")
    return pages