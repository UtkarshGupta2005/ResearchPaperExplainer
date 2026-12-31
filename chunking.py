import re
import pymupdf4llm
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from config import MARKDOWN_EXTRACT, MAX_HEADING_CHARS, MIN_CHUNK_CHARS, SECTION_PREFIX, log

# ── PDF text extraction + chunking ───────────────────────────────────────────

HEADER_LEVELS = ("h1", "h2", "h3", "h4")
HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")],
    strip_headers=False,
)

DIVIDER=re.compile(r"\s*:?-+:?\s*")
def cells(line:str):
    return re.split(r"(?<!\\)\|",line.strip().strip("|"))

def table_start(lines,i):
    if i+1>=len(lines) or "|" not in lines[i]:
        return False

    rule=cells(lines[i+1])
    return ("|" in lines[i+1]
        and len(cells(lines[i]))==len(rule)
        and all(DIVIDER.fullmatch(c) for c in rule)
    )


def extract_pages(pdf_path: str):
    """(pages, page_count). Markdown extraction keeps tables as tables and
    detects headings; nothing is stripped, so symbols, subscripts and Unicode
    survive. Falls back to plain text if it fails or finds nothing."""
    markdown_pages={}
    if MARKDOWN_EXTRACT:
        try:
            raw = pymupdf4llm.to_markdown(pdf_path, page_chunks=True, use_ocr=False)
            missing=[]
            for i,page in enumerate(raw):
                text=page.get("text") or ""
                if text.strip():
                    markdown_pages[i]=Document(page_content=text,metadata={"page":i,"extraction":"markdown"})
                else:
                    missing.append(i)

            if markdown_pages and not missing:
                return list(markdown_pages.values()),len(raw)

            log.warning("Incomplete Markdown extraction : %d missing pages",len(missing))

        except Exception:
            log.warning("Markdown extraction failed",exc_info=True)
            markdown_pages.clear()

    plain_pages=PyMuPDFLoader(pdf_path).load()
    pages = []
    for i,page in enumerate(plain_pages):
        page_index=page.metadata.get("page",i)
        if page_index in markdown_pages:
            pages.append(markdown_pages[page_index])
        
        elif page.page_content.strip():
            pages.append(
                Document(
                    page_content=page.page_content,
                    metadata={
                        **page.metadata,
                        "page":page_index,
                        "extraction":"plain"
                    }
                )
            )

        else:
            log.warning("No extractable text on page %d",page_index+1)
    return pages, len(plain_pages)


def clean_heading(text: str) -> str:
    return (text or "").strip().strip("*_` ").strip()


def update_trail(trail: dict, meta: dict):
    """Heading path that carries over from section to section and page to page."""
    for i, level in enumerate(HEADER_LEVELS):
        if level not in meta:
            continue
        value = clean_heading(meta.get(level))

        if not value or len(value)>MAX_HEADING_CHARS:
            continue

        if trail.get(level)!=value:
            trail[level]=value
        
            for deeper in HEADER_LEVELS[i + 1:]:
                if deeper not in meta:
                    trail.pop(deeper, None)


def split_blocks(text: str):
    lines=text.splitlines()
    start=i=0

    while i<len(lines):
        if not table_start(lines,i):
            i+=1
            continue

        prose="\n".join(lines[start:i]).strip()

        if prose:
            yield "prose",prose

        start=i
        closed=lines[i].rstrip().endswith("|")
        width=len(cells(lines[i]))
        i+=2

        while (i<len(lines) and "|" in lines[i] and (not closed or lines[i].rstrip().endswith("|"))
            and len(cells(lines[i]))==width and not table_start(lines, i)):
            i+=1
        yield "table","\n".join(lines[start:i])
        start=i
    tail="\n".join(lines[start:]).strip()
    if tail:
        yield "prose",tail

def table_pieces(block:str, limit:int):
    header, divider, *rows=block.splitlines()
    head=header+"\n"+divider
    part=head
    for row in rows:
        if part!=head and len(part)+1+len(row)>limit:
            yield part
            part=head
        part+="\n"+row
    
    if part!=head:
        yield part    

MATH_RE=re.compile(
    r"(?:"
    r"[=<>≤≥≈≠±×÷∑∏√∞∫∂∇^]"
    r"|[α-ωΑ-Ω]"
    r"|[₀-₉⁰¹²³⁴⁵⁶⁷⁸⁹]"
    r"|\\(?:frac|sqrt|sum|prod|int|theta|alpha|beta)\b"
    r"|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?%?"
    r")"
)

TABLE_CAPTION_RE=re.compile(
    r"^\s*(?:\*{1,2})?table\s+"
    r"(?:\d+(?:\.\d+)*|[IVXLCDM]+)"
    r"(?:\b|[.:])",
    re.I
)

def split_documents(pages, chunk_size: int, chunk_overlap: int, document_id: str = ""):
    # No "." separator: it cut decimals ("28.4") and abbreviations in half.
    if chunk_size<=0:
        raise ValueError("chunk_size must be positive")

    if not 0<=chunk_overlap<chunk_size:
        raise ValueError("Invalid chunk overlap")
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", " ", ""])
    chunks=[]
    trail={}
    for page in pages:

        page_index = page.metadata.get("page")

        if type(page_index) is not int or page_index<0:
            raise ValueError("Missing or invalid page metadata")

        page_label=page_index+1
        for section in HEADER_SPLITTER.split_text(page.page_content):
            update_trail(trail, section.metadata)
            crumb = " > ".join(trail[level] for level in HEADER_LEVELS if level in trail)
            caption=""
            for kind, block in split_blocks(section.page_content):
                if kind=="table":
                    pieces=table_pieces(block,chunk_size)
                else:
                    pieces=splitter.split_text(block)
                    last_line=block.strip().splitlines()[-1]
                    caption=(last_line if TABLE_CAPTION_RE.match(last_line) else "")

                for piece in pieces:
                    piece=piece.strip()

                    if not piece:
                        continue

                    if (kind!="table" and len(piece)<MIN_CHUNK_CHARS and not MATH_RE.search(piece) and not TABLE_CAPTION_RE.match(piece)):
                        continue
                    
                    prefix=[]

                    if SECTION_PREFIX and crumb:
                        prefix.append(f"[Section:{crumb}]")

                    if kind=="table" and caption:
                        prefix.append(caption)

                    body="\n".join(prefix+[piece])
                    index=len(chunks)
                    chunks.append(
                        Document(
                            page_content=body,
                            metadata={
                                "page": page_index,
                                "page_label": page_label,
                                "page_start": page_label,
                                "page_end": page_label,
                                "document_id": document_id,
                                "section": crumb,
                                "content_type": "table" if kind == "table" else "text",
                                "table_caption": caption if kind=="table" else "",
                                "n_chars": len(piece),
                                "chunk_index":index,
                                "chunk_id":f"{document_id}:{index}",
                                "extraction":page.metadata.get("extraction","unknown")
                            }
                        )
                    )

                if kind=="table":
                    caption=""
    return chunks