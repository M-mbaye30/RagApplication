"""Découpage des PDF : prose par phrases, tableaux avec leur titre et leurs en-têtes.

Un tableau budgétaire coupé tous les N caractères perd ses années : la ligne
« Déficit budgétaire -1 156,3 -756,0 -813,4 » ne dit plus à quoi correspond
chaque montant. Ici, chaque morceau de tableau répète le titre et les en-têtes.

L'extraction utilise `pdftotext -layout` (paquet poppler-utils), qui conserve les
colonnes. Il n'est nécessaire que pour reconstruire l'index, pas pour l'application.
"""

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


MAX_CHARS = 900
OVERLAP_SENTENCES = 1
ROWS_PER_CHUNK = 8

_NUMBER = r"[-+]?\s?\d{1,3}(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?\s?%?"
_CELL = re.compile(rf"^(?:{_NUMBER}|-|n\.?d\.?)$")
_TITLE = re.compile(r"^\s*(tableau|graphique|figure)\s*\d*\s*[:.]", re.IGNORECASE)
_SECTION = re.compile(r"^\s*(?:([IVX]+)|\d+)\s*\.\s*[A-ZÀ-Ý]{3}")
_YEAR = re.compile(r"\b20\d\d\b|\b2 0\d\d\b")
_BOILERPLATE = re.compile(
    r"^\s*(DPBEP 20\d\d-20\d\d|Page \d+ sur \d+|PR_SMQ_ERG_\d+|"
    r"Stratégie de Gestion de la Dette à Moyen-Terme – 20\d\d-20\d\d\s+\d+)\s*$"
)


@dataclass
class Chunk:
    content: str
    metadata: Dict = field(default_factory=dict)


def _cells(line: str) -> List[str]:
    """Sépare une ligne en cellules (au moins deux espaces entre colonnes)."""
    # Dernières colonnes « 2028 2026-2028 » parfois séparées par un seul espace.
    line = re.sub(r"(20\d\d) (?=20\d\d(?:-20\d\d)?\s*$)", r"\1  ", line)
    return [c.strip() for c in re.split(r"\s{2,}", line.strip()) if c.strip()]


def _join_signs(line: str) -> str:
    """Recolle les signes « - » détachés de leur montant (« -     1 156,3 - 756,0 »).

    Un tiret seul peut aussi être une case vide (« 24,6   -   40,9 ») : on ne recolle
    que si un tiret suit directement un nombre, signe d'une ligne de montants négatifs.
    """
    if re.search(r"\d -(?=\s)", line):
        return re.sub(r"(?<=\s)-\s+(?=\d)", "  -", line)
    return line


def is_table_row(line: str) -> bool:
    """Une ligne de tableau : un ou deux libellés puis au moins deux nombres."""
    cells = _cells(_join_signs(line))
    numeric = [bool(_CELL.match(c)) for c in cells]
    return sum(numeric) >= 2 and numeric[-1] and len(cells) - sum(numeric) <= 2


def _is_header(line: str) -> bool:
    return len(_cells(line)) >= 2 or (bool(_YEAR.search(line)) and len(line.strip()) < 60)


def _format_row(line: str, columns: int = 0) -> str:
    cells = _cells(_join_signs(line))
    # Plus de cellules que les autres lignes : les « - » isolés sont des signes.
    if columns and len(cells) > columns and "-" in cells:
        merged = " | ".join(cells)
        return re.sub(r"(?<=\| )- \| (?=\d)", "-", merged)
    return " | ".join(cells)


def split_blocks(lines: List[str]) -> List[Dict]:
    """Regroupe les lignes d'une page en blocs « text » et « table »."""
    blocks: List[Dict] = []
    text: List[str] = []
    i = 0
    while i < len(lines):
        if not is_table_row(lines[i]):
            text.append(lines[i])
            i += 1
            continue

        # Remonter les en-têtes et le titre placés juste au-dessus du tableau.
        header: List[str] = []
        title = ""
        above = next((k for k in range(1, 7) if k <= len(text) and _TITLE.match(text[-k])), 0)
        if above:
            title = text[-above].strip()
            header = text[len(text) - above + 1:]
            del text[-above:]
        else:
            while text and len(header) < 3 and _is_header(text[-1]):
                header.insert(0, text.pop())

        rows: List[str] = []
        gap: List[str] = []
        while i < len(lines):
            if is_table_row(lines[i]):
                rows.extend(gap)
                gap = []
                rows.append(lines[i])
            elif len(gap) < 2 and len(lines[i].strip()) < 60 and len(_cells(lines[i])) <= 2 and not _TITLE.match(lines[i]):
                gap.append(lines[i])  # libellé sur plusieurs lignes ou sous-titre
            else:
                break
            i += 1
        i -= len(gap)

        # Une première ligne faite d'années seules est un en-tête, pas une donnée.
        while rows and all(re.fullmatch(r"2 ?0\d\d(-20\d\d)?", c) for c in _cells(rows[0])):
            header.append(rows.pop(0))

        if text:
            blocks.append({"type": "text", "lines": text})
            text = []
        blocks.append({"type": "table", "title": title, "header": header, "rows": rows})
    if text:
        blocks.append({"type": "text", "lines": text})
    return blocks


def _split_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    for s in re.split(r"(?<=[.;:!?])\s+(?=[A-ZÀ-Ý•(\-\d])", text):
        while len(s) > MAX_CHARS:  # phrase très longue : couper sur un espace
            cut = s.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            sentences.append(s[:cut])
            s = s[cut:].strip()
        if s:
            sentences.append(s)
    return sentences


def chunk_text(text: str) -> List[str]:
    chunks: List[str] = []
    current: List[str] = []
    for sentence in _split_sentences(re.sub(r"\s+", " ", text).strip()):
        if current and len(" ".join(current + [sentence])) > MAX_CHARS:
            chunks.append(" ".join(current))
            current = current[-OVERLAP_SENTENCES:]
            if len(" ".join(current + [sentence])) > MAX_CHARS:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_table(title: str, header: List[str], rows: List[str]) -> List[str]:
    """Découpe un tableau en répétant titre, en-têtes et rubrique courante."""
    rows = [h for h in header if _SECTION.match(h)] + rows
    header = [h for h in header if not _SECTION.match(h)]
    head = [h for h in [title] + [_format_row(h) for h in header] if h]
    widths = [len(_cells(r)) for r in rows if is_table_row(r)]
    columns = max(set(widths), key=widths.count) if widths else 0

    chunks: List[str] = []
    current: List[str] = []
    section: List[str] = []  # [« I.RECETTES », « 1.BUDGET GENERAL »]

    def flush():
        if current:
            chunks.append("\n".join(head + opening + current))
            current.clear()

    opening: List[str] = []
    for row in rows:
        match = _SECTION.match(row)
        if match:
            flush()
            section = [row.strip()] if match.group(1) else section[:1] + [row.strip()]
            continue
        if len(current) >= ROWS_PER_CHUNK:
            flush()
        if not current:
            opening = list(section)
        current.append(_format_row(row, columns))
    flush()
    return chunks


def chunk_pdf(path: Path, label: str) -> List[Chunk]:
    """Découpe un PDF. `label` est le nom lisible du document, ajouté à chaque passage."""
    chunks: List[Chunk] = []
    text = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True, text=True
    ).stdout
    for page_num, raw in enumerate(text.split("\f"), 1):
        lines = [l for l in raw.splitlines() if l.strip() and not _BOILERPLATE.match(l)]
        index = 0
        for block in split_blocks(lines):
            if block["type"] == "table":
                parts = chunk_table(block["title"], block["header"], block["rows"])
            else:
                parts = chunk_text("\n".join(block["lines"]))
            for part in parts:
                if len(re.sub(r"\W", "", part)) < 20:
                    continue
                chunks.append(Chunk(
                    content=f"[{label}, page {page_num}]\n{part}",
                    metadata={
                        "source": path.name,
                        "page": page_num,
                        "chunk_index": index,
                        "type": block["type"],
                    },
                ))
                index += 1
    return chunks
