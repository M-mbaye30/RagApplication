"""Paramètres d'appel OpenAI communs à la génération et à la reformulation."""

from typing import Dict

from src.config import Config


def completion_params(model: str, max_tokens: int, temperature: float) -> Dict:
    """Paramètres acceptés par le modèle.

    Les modèles GPT-4 acceptent `temperature` ; les suivants utilisent
    `reasoning_effort`, et on ne leur envoie donc pas de température.
    """
    params: Dict = {"model": model, "max_completion_tokens": max_tokens}
    if model.startswith("gpt-4"):
        params["temperature"] = temperature
    elif Config.LLM_REASONING_EFFORT:
        params["reasoning_effort"] = Config.LLM_REASONING_EFFORT
    return params
