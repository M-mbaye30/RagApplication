"""Styles et petits composants HTML partagés par les pages."""

import re
from html import escape
from typing import Dict, List

import streamlit as st

from src.ui.graph_view import TYPES, document_label

_CSS = """
<style>
.stDeployButton, #MainMenu, footer { display: none; }
[data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
.legend { margin-bottom: .5rem; display: flex; flex-wrap: wrap; gap: .4rem 1.25rem; font-size: .9rem; color: #43534B; }
.legend i { display: inline-block; width: .75rem; height: .75rem; border-radius: 50%; margin-right: .4rem; }
.source { border: 1px solid #DCE4DF; border-radius: .5rem; margin: .5rem 0; background: #fff; }
.source summary { cursor: pointer; padding: .7rem 1rem; list-style-position: inside; }
.source summary:focus-visible { outline: 2px solid #0F6B4F; border-radius: .4rem; }
.source summary b { font-weight: 600; }
.source summary span { color: #52625A; margin-left: .5rem; font-size: .9rem; }
.source .body { border-top: 1px solid #E8EEEA; padding: .8rem 1rem; font-size: .92rem; line-height: 1.6; overflow-x: auto; }
.source table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
.source td { border: 0; border-bottom: 1px solid #E8EEEA; padding: .35rem .6rem; text-align: right; white-space: nowrap; }
.source td:first-child { text-align: left; white-space: normal; min-width: 11rem; }
.source tr.head td { font-weight: 600; }
</style>
"""


def load_css():
    st.markdown(_CSS, unsafe_allow_html=True)


def number(value: int) -> str:
    return f"{value:,}".replace(",", "\u202f")


def legend():
    items = "".join(f'<span><i style="background:{t["color"]}"></i>{t["label"]}</span>' for t in TYPES.values())
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)


def passage_html(document: str) -> str:
    """Contenu d'un passage : les lignes « a | b | c » deviennent un vrai tableau."""
    lines = document.split("\n")
    if lines[0].startswith("["):  # « [document, page N] », déjà affiché dans le titre
        lines = lines[1:]
    rows = [line.split(" | ") for line in lines]
    width = max((len(r) for r in rows), default=1)
    if width < 3:
        return f"<p>{escape(' '.join(lines))}</p>"

    html = []
    for cells in rows:
        if len(cells) == 1:
            html.append(f'<tr class="head"><td colspan="{width}">{escape(cells[0])}</td></tr>')
            continue
        is_header = not any(re.search(r"\d,\d|\d%", c) for c in cells)
        padding = [""] * (width - len(cells))
        # Un en-tête sans libellé s'aligne à droite, sur les colonnes de chiffres.
        cells = padding + cells if is_header else cells + padding
        html.append(
            f'<tr{" class=head" if is_header else ""}>' + "".join(f"<td>{escape(c)}</td>" for c in cells) + "</tr>"
        )
    return f"<table>{''.join(html)}</table>"


def source_cards(sources: List[Dict]):
    cards = []
    for i, source in enumerate(sources, 1):
        meta = source["metadata"]
        kind = "tableau" if meta.get("type") == "table" else "texte"
        cards.append(
            f'<details class="source"><summary><b>{i}. {escape(document_label(meta.get("source", "")))}, '
            f'page {meta.get("page", "?")}</b><span>{kind}</span></summary>'
            f'<div class="body">{passage_html(source["document"])}</div></details>'
        )
    st.markdown("".join(cards), unsafe_allow_html=True)
