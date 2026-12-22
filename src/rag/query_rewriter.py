# src/rag/query_rewriter.py
"""Reformulation de requête pour rendre les questions de suivi autonomes (conversation multi-tours)."""

from typing import List, Dict
from openai import OpenAI
from dotenv import load_dotenv

from src.config import Config
from src.rag.llm import completion_params

load_dotenv()

_client = OpenAI()

_PROMPT = """Tu es un assistant qui reformule des questions de suivi en questions autonomes et complètes.

Historique récent :
{history}

Question de suivi : {query}

Règles :
- Si la question fait référence à quelque chose de l'historique ("et pour ça ?", "le montant ?", "explique davantage"), reformule-la en intégrant le contexte manquant.
- Si la question est déjà autonome et complète, retourne-la telle quelle sans modification.
- Réponds UNIQUEMENT avec la question reformulée, sans explication ni ponctuation ajoutée."""


def rewrite_query(query: str, history: List[Dict]) -> str:
    """
    Reformule la question pour la rendre autonome si elle dépend de l'historique.
    Retourne la question originale si l'historique est vide ou si l'appel échoue.
    """
    if not history:
        return query

    # Limiter à 3 derniers échanges pour rester léger
    recent = history[-6:]
    history_text = "\n".join(
        f"{'Utilisateur' if msg['role'] == 'user' else 'Assistant'}: {msg['content'][:300]}"
        for msg in recent
    )

    try:
        response = _client.chat.completions.create(
            messages=[{
                "role": "user",
                "content": _PROMPT.format(history=history_text, query=query)
            }],
            **completion_params(Config.LLM_MODEL, max_tokens=150, temperature=0.0),
        )
        rewritten = response.choices[0].message.content.strip()
        return rewritten if rewritten else query
    except Exception:
        return query
