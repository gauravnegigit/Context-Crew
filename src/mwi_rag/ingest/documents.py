"""Page- and section-aware evidence for the four observed document formats."""

import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from pypdf import PdfReader

from ..profile import WORD_XML
from .models import Evidence, entity_mentions


MAX_TOKENS = 650
OVERLAP_TOKENS = 75
TOKEN = re.compile(r"\w+|[^\w\s]")
NUMBERED_HEADING = re.compile(r"^[1-9]\d?\.(?:\d+(?:\.\d+)*\.?)?\s+[A-Za-z]")
RELEASE_HEADING = re.compile(r"^RELEASE\s+v\d", re.IGNORECASE)
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
METADATA_PATTERNS = {
    "document_id": r"Document ID[\s:*]+([A-Z][A-Z0-9-]*-\d[A-Z0-9-]*)",
    "document_version": r"(?:Document )?Version[\s:*]+(v?\d[\w.-]*)",
    "effective_date": r"Effective Date[\s:*]+(\d{4}-\d{2}-\d{2})",
}


@dataclass(frozen=True)
class Block:
    position: int
    text: str
    heading: str | None = None


@dataclass(frozen=True)
class DocumentTable:
    source_path: str
    block_number: int
    rows: list[list[str]]


def _sections(blocks: list[Block]):
    section: list[Block] = []
    has_body = False
    for block in blocks:
        if block.heading and has_body:
            yield section
            section = []
            has_body = False
        section.append(block)
        if block.text.strip() and not block.heading and not block.text.startswith("MWI Pvt. Ltd. |"):
            has_body = True
    if any(item.text.strip() for item in section):
        yield section


def _line_fragments(block: Block):
    tokens = list(TOKEN.finditer(block.text))
    if len(tokens) <= MAX_TOKENS:
        yield block.text, len(tokens)
        return
    # Split only overlong source lines. Preserve their original locator.
    start = 0
    for offset in range(0, len(tokens), MAX_TOKENS):
        limit = offset + MAX_TOKENS
        end = tokens[limit].start() if limit < len(tokens) else len(block.text)
        yield block.text[start:end], min(MAX_TOKENS, len(tokens) - offset)
        start = end


def _chunks(section: list[Block]):
    fragments: list[tuple[int, str, int]] = []
    size = 0
    for block in section:
        for text, count in _line_fragments(block):
            if size + count > MAX_TOKENS:
                yield fragments, size
                overlap = 0
                suffix = []
                for previous in reversed(fragments):
                    if overlap + previous[2] > min(OVERLAP_TOKENS, MAX_TOKENS - count):
                        break
                    suffix.append(previous)
                    overlap += previous[2]
                fragments = list(reversed(suffix))
                size = overlap
            fragments.append((block.position, text, count))
            size += count
    if size:
        yield fragments, size


def _doc_metadata(text: str) -> dict:
    return {
        field: match[1]
        for field, pattern in METADATA_PATTERNS.items()
        if (match := re.search(pattern, text, re.IGNORECASE))
    }


def _emit(
    sections,
    source_path: str,
    format_name: str,
    document_metadata: dict,
    *,
    page: int | None = None,
    parent: Evidence | None = None,
):
    filename = Path(source_path).name
    for section_number, section in enumerate(sections, 1):
        first = next(block for block in section if block.text.strip())
        headings = [block.heading for block in section if block.heading]
        heading = headings[-1] if headings else None
        locator_type = "block" if format_name == "docx" else "line"
        locator_prefix = "B" if locator_type == "block" else "L"
        anchor = f"p{page}" if page is not None else f"section-{locator_prefix}{first.position}"
        for number, (fragments, count) in enumerate(_chunks(section), 1):
            content = "\n".join(text for _, text, _ in fragments).strip("\n")
            start, end = fragments[0][0], fragments[-1][0]
            metadata = {
                **document_metadata,
                "format": format_name,
                "heading": heading,
                "headings": headings,
                "section_number": section_number,
                "chunk_number": number,
                "estimated_tokens": count,
                "range": {"unit": locator_type, "start": start, "end": end},
            }
            if page is not None:
                metadata["page"] = page
                metadata["range"]["unit"] = "extracted_page_line"
            if parent:
                metadata["parent_email_id"] = parent.source_id
                metadata["attachment_lines"] = [start, end]
                yield Evidence(
                    f"attachment:{parent.source_id}:{filename}#L{start}-L{end}:{number}",
                    "attachment", source_path, filename, f"L{start}-L{end}",
                    content, parent.citation, title=heading or filename,
                    timestamp_utc=parent.timestamp_utc, parent_evidence_id=parent.evidence_id,
                    metadata=metadata, entities=entity_mentions(parent.source_id, content),
                )
            else:
                yield Evidence(
                    f"document:{filename}#{anchor}:{section_number}:{number}",
                    "document", source_path, filename, anchor,
                    content, f"[DOC: {filename}#{anchor}]", title=heading or filename,
                    metadata=metadata, entities=entity_mentions(content),
                )


def _line_blocks(text: str, kind: str) -> list[Block]:
    blocks = []
    fenced = False
    for number, line in enumerate(text.splitlines(), 1):
        heading = None
        if kind == "md":
            if line.lstrip().startswith(("```", "~~~")):
                fenced = not fenced
            if not fenced and (match := MARKDOWN_HEADING.match(line)):
                heading = match[1].strip()
        elif NUMBERED_HEADING.match(line) or (kind == "txt" and RELEASE_HEADING.match(line)):
            heading = line.strip()
        blocks.append(Block(number, line, heading))
    return blocks


def _xml_text(paragraph: ElementTree.Element) -> str:
    namespace = f"{{{WORD_XML['w']}}}"
    pieces = []
    for item in paragraph.iter():
        if item.tag == namespace + "t":
            pieces.append(item.text or "")
        elif item.tag == namespace + "tab":
            pieces.append("\t")
        elif item.tag in (namespace + "br", namespace + "cr"):
            pieces.append("\n")
    return "".join(pieces)


def _docx(path: Path, source_path: str):
    with ZipFile(path) as archive:
        xml = ElementTree.fromstring(archive.read("word/document.xml"))
    body = xml.find("w:body", WORD_XML)
    if body is None:
        raise ValueError(f"Missing OOXML body in {source_path}")
    namespace = f"{{{WORD_XML['w']}}}"
    blocks = []
    for number, element in enumerate(body, 1):
        if element.tag == namespace + "p":
            text = _xml_text(element)
            heading = text if NUMBERED_HEADING.match(text) else None
            blocks.append(Block(number, text, heading))
        elif element.tag == namespace + "tbl":
            rows = [
                ["\n".join(_xml_text(p) for p in cell.findall(".//w:p", WORD_XML))
                 for cell in row.findall("w:tc", WORD_XML)]
                for row in element.findall("w:tr", WORD_XML)
            ]
            yield DocumentTable(source_path, number, rows)
            for row in rows:
                blocks.append(Block(number, " | ".join(cell.replace("\n", " ") for cell in row)))
    text = "\n".join(block.text for block in blocks)
    yield from _emit(_sections(blocks), source_path, "docx", _doc_metadata(text))


def document_file(root: Path, path: Path):
    kind = path.suffix[1:]
    source_path = path.relative_to(root).as_posix()
    if kind == "pdf":
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            metadata = {}
            for page_number, page in enumerate(reader.pages, 1):
                layout = page.extract_text(extraction_mode="layout").strip("\n")
                if not layout.strip():
                    layout = page.extract_text()
                if not layout.strip():
                    raise ValueError(f"No extractable text in {source_path}, page {page_number}")
                if page_number == 1:
                    metadata = _doc_metadata(layout)
                yield from _emit(
                    _sections(_line_blocks(layout, kind)), source_path, kind, metadata,
                    page=page_number,
                )
    elif kind == "docx":
        yield from _docx(path, source_path)
    else:
        text = path.read_text(encoding="utf-8-sig")
        yield from _emit(_sections(_line_blocks(text, kind)), source_path, kind, _doc_metadata(text))


def document_items(root: Path):
    for path in sorted((root / "documents").iterdir(), key=lambda file: file.name):
        yield from document_file(root, path)


def attachment_evidence(root: Path, filename: str, parent: Evidence):
    source_path = f"emails/attachments/{filename}"
    text = (root / source_path).read_text(encoding="utf-8-sig")
    yield from _emit(
        _sections(_line_blocks(text, "txt")), source_path, "txt", _doc_metadata(text), parent=parent,
    )
