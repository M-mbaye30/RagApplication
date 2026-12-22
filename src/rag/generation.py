# src/rag/generation.py
"""Module pour la génération de réponses avec LLM"""

from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Client OpenAI
client = OpenAI()


def generate_response_stream(
    prompt: str,
    model: str,
    temperature: float = 0.6,
    top_p: float = 0.8,
    history: Optional[List[Dict]] = None,
):
    """
    Génère une réponse du LLM en streaming avec support de l'historique de conversation.

    Args:
        prompt: Le prompt courant (contexte RAG + question actuelle)
        model: Le modèle à utiliser (ex: gpt-4o-mini)
        temperature: Paramètre de créativité (0.0-1.0)
        top_p: Paramètre de nucleus sampling
        history: Échanges précédents [{"role": "user"|"assistant", "content": "..."}]
                 Limité aux 6 derniers messages (3 échanges) pour maîtriser les tokens.
    """
    messages = []

    # Injecter l'historique avant le message courant (max 3 échanges = 6 messages)
    if history:
        messages.extend(history[-6:])

    messages.append({"role": "user", "content": prompt})

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        max_tokens=2048,
        stream=True,
    )
    return stream
