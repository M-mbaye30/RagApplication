# src/rag/intent.py
"""Détection d'intention pour court-circuiter le pipeline RAG sur les requêtes conversationnelles."""

import re
from typing import Tuple

# Patterns de small talk — réponse directe sans RAG
_SMALL_TALK_PATTERNS = [
    # --- Salutations ---
    r"^(bonjour|bonsoir|bonne\s+nuit|salut|coucou|hello|hi|hey|yo|wesh|salam|assalam|bonne\s+matinée)\b",
    r"^(good\s+(morning|afternoon|evening|night))\b",

    # --- État / courtoisie ---
    r"\b(comment\s+(tu\s+vas|vous\s+allez|ça\s+va|ca\s+va|tu\s+te\s+portes|vous\s+portez[\s-]vous))\b",
    r"^(ça\s+va|ca\s+va|çava|cava)\b",
    r"\b(tu\s+vas\s+bien|vous\s+allez\s+bien|everything\s+ok|are\s+you\s+ok)\b",
    r"\b(bien|pas\s+mal|super|très\s+bien|nickel|impeccable)\b.{0,20}(merci|et\s+toi|et\s+vous)",

    # --- Qui es-tu / présentation ---
    r"\b(qui\s+es[\s-]tu|qui\s+êtes[\s-]vous|t[u']es\s+qui|c'est\s+quoi|c'est\s+qui)\b",
    r"\b(qu'est[\s-]ce\s+que\s+tu\s+es|présente[\s-]toi|présente\s+toi|présentation)\b",
    r"\b(what\s+are\s+you|who\s+are\s+you|what\s+is\s+your\s+name|what('s|\s+is)\s+your\s+name)\b",
    r"\b(tu\s+t'appelles\s+comment|vous\s+vous\s+appelez\s+comment|ton\s+nom|votre\s+nom)\b",
    r"\b(c'est\s+quoi\s+ton\s+(rôle|but|mission|objectif)|tu\s+sers\s+à\s+quoi)\b",
    r"\b(tu\s+es\s+(un\s+)?(bot|robot|ia|intelligence\s+artificielle|chatbot|assistant))\b",
    r"\b(es[\s-]tu\s+(un\s+)?(humain|robot|ia|bot|chatbot))\b",

    # --- Remerciements ---
    r"^(merci|thank\s*you|thanks|thx|ty|sympa|super|parfait|excellent|bravo|génial|top|nickel|cool|👍)\b",
    r"\b(merci\s+(beaucoup|bien|infiniment|pour\s+tout|pour\s+ton\s+aide|pour\s+votre\s+aide))\b",
    r"\b(c'est\s+(super|génial|parfait|excellent|très\s+bien|bien)\s*(merci)?)\b",

    # --- Au revoir ---
    r"^(au\s+revoir|bye|goodbye|à\s+bientôt|bonne\s+journée|bonne\s+soirée|adieu|ciao|tchao|à\s+plus|a\s+plus|à\+|@\+)\b",
    r"^(bonne\s+continuation|bonne\s+chance|à\s+la\s+prochaine|on\s+se\s+revoit)\b",

    # --- Capacités / aide ---
    r"^(aide[\s-]moi|help|aidez[\s-]moi|j'ai\s+besoin\s+d'aide)\s*$",
    r"\b(que\s+peux[\s-]tu\s+faire|qu'est[\s-]ce\s+que\s+tu\s+(fais|sais\s+faire)|tes\s+capacités|tu\s+peux\s+faire\s+quoi)\b",
    r"\b(what\s+can\s+you\s+do|how\s+can\s+you\s+help|what\s+do\s+you\s+know)\b",
    r"\b(comment\s+tu\s+fonctionnes|comment\s+fonctionne\s+(cet?\s+)?assistant|comment\s+tu\s+marches)\b",
    r"\b(t'es\s+capable\s+de\s+quoi|tu\s+connais\s+quoi|tu\s+sais\s+quoi)\b",

    # --- Questions hors-sujet triviales ---
    r"^(ok|okay|d'accord|dacord|compris|je\s+vois|oui|non|si|ah\s+ok|ah\s+bon|ah\s+d'accord)\s*[!.?]*$",
    r"^(lol|mdr|ptdr|haha|hehe|😂|😄|🤣)\s*$",
    r"^(test|testing|essai|1\s*2\s*3|ping|pong)\s*$",

    # --- Insultes / frustration (répondre poliment) ---
    r"^(nul|nul+e?|mauvais|horrible|catastrophe|déçu|inutile)\b",

    # --- Questions existentielles sur l'IA ---
    r"\b(tu\s+(penses|ressens|aimes|détestes|dors|manges|rêves))\b",
    r"\b(t'as\s+(des\s+)?(sentiments|émotions|conscience))\b",
    r"\b(es[\s-]tu\s+(conscient|vivant|intelligent|doué))\b",
    r"\b(tu\s+es\s+(créé|développé|fait|conçu)\s+par\s+qui)\b",
    r"\b(quelle\s+(version|ia|technologie)\s+(tu\s+utilises|est\s+utilisée))\b",
]

_PRESENTATION = """Je suis **KNOW-SN**, un assistant spécialisé dans l'analyse des documents budgétaires officiels du Sénégal.

Je peux vous aider à :
- Comprendre le **DPBEP 2026-2028** (Document de Programmation Budgétaire et Économique Pluriannuelle)
- Analyser la **stratégie de gestion de la dette à moyen terme**
- Répondre à toute question sur les orientations budgétaires et économiques du Sénégal

Posez-moi votre question et je vous répondrai avec précision."""

# (pattern_index, réponse) — chaque groupe de patterns a sa réponse adaptée
_PATTERN_GROUPS = [
    # Salutations → accueil + présentation courte
    (
        [
            r"^(bonjour|bonsoir|bonne\s+nuit|salut|coucou|hello|hi|hey|yo|wesh|salam|assalam|bonne\s+matinée)\b",
            r"^(good\s+(morning|afternoon|evening|night))\b",
        ],
        "Bonjour ! Comment puis-je vous aider aujourd'hui ?\n\n" + _PRESENTATION,
    ),
    # État / courtoisie → réponse sympa + invitation
    (
        [
            r"\b(comment\s+(tu\s+vas|vous\s+allez|ça\s+va|ca\s+va|tu\s+te\s+portes|vous\s+portez[\s-]vous))\b",
            r"^(ça\s+va|ca\s+va|çava|cava)\b",
            r"\b(tu\s+vas\s+bien|vous\s+allez\s+bien|everything\s+ok|are\s+you\s+ok)\b",
            r"\b(bien|pas\s+mal|super|très\s+bien|nickel|impeccable)\b.{0,20}(merci|et\s+toi|et\s+vous)",
        ],
        "Je fonctionne parfaitement, merci ! Prêt à répondre à vos questions sur les documents budgétaires du Sénégal.",
    ),
    # Qui es-tu / présentation
    (
        [
            r"\b(qui\s+es[\s-]tu|qui\s+êtes[\s-]vous|t[u']es\s+qui|c'est\s+quoi|c'est\s+qui)\b",
            r"\b(qu'est[\s-]ce\s+que\s+tu\s+es|présente[\s-]toi|présente\s+toi|présentation)\b",
            r"\b(what\s+are\s+you|who\s+are\s+you|what\s+is\s+your\s+name|what('s|\s+is)\s+your\s+name)\b",
            r"\b(tu\s+t'appelles\s+comment|vous\s+vous\s+appelez\s+comment|ton\s+nom|votre\s+nom)\b",
            r"\b(c'est\s+quoi\s+ton\s+(rôle|but|mission|objectif)|tu\s+sers\s+à\s+quoi)\b",
            r"\b(tu\s+es\s+(un\s+)?(bot|robot|ia|intelligence\s+artificielle|chatbot|assistant))\b",
            r"\b(es[\s-]tu\s+(un\s+)?(humain|robot|ia|bot|chatbot))\b",
            r"\b(tu\s+es\s+(créé|développé|fait|conçu)\s+par\s+qui)\b",
            r"\b(quelle\s+(version|ia|technologie)\s+(tu\s+utilises|est\s+utilisée))\b",
        ],
        _PRESENTATION,
    ),
    # Remerciements
    (
        [
            r"^(merci|thank\s*you|thanks|thx|ty|sympa|super|parfait|excellent|bravo|génial|top|nickel|cool|👍)\b",
            r"\b(merci\s+(beaucoup|bien|infiniment|pour\s+tout|pour\s+ton\s+aide|pour\s+votre\s+aide))\b",
            r"\b(c'est\s+(super|génial|parfait|excellent|très\s+bien|bien)\s*(merci)?)\b",
        ],
        "Avec plaisir ! N'hésitez pas si vous avez d'autres questions sur les documents budgétaires.",
    ),
    # Au revoir
    (
        [
            r"^(au\s+revoir|bye|goodbye|à\s+bientôt|bonne\s+journée|bonne\s+soirée|adieu|ciao|tchao|à\s+plus|a\s+plus|à\+|@\+)\b",
            r"^(bonne\s+continuation|bonne\s+chance|à\s+la\s+prochaine|on\s+se\s+revoit)\b",
        ],
        "Au revoir ! Bonne journée, et n'hésitez pas à revenir pour toute question sur les documents du Sénégal.",
    ),
    # Capacités / aide
    (
        [
            r"^(aide[\s-]moi|help|aidez[\s-]moi|j'ai\s+besoin\s+d'aide)\s*$",
            r"\b(que\s+peux[\s-]tu\s+faire|qu'est[\s-]ce\s+que\s+tu\s+(fais|sais\s+faire)|tes\s+capacités|tu\s+peux\s+faire\s+quoi)\b",
            r"\b(what\s+can\s+you\s+do|how\s+can\s+you\s+help|what\s+do\s+you\s+know)\b",
            r"\b(comment\s+tu\s+fonctionnes|comment\s+fonctionne\s+(cet?\s+)?assistant|comment\s+tu\s+marches)\b",
            r"\b(t'es\s+capable\s+de\s+quoi|tu\s+connais\s+quoi|tu\s+sais\s+quoi)\b",
        ],
        _PRESENTATION,
    ),
    # Acquiescements / messages vides de sens
    (
        [
            r"^(ok|okay|d'accord|dacord|compris|je\s+vois|oui|non|si|ah\s+ok|ah\s+bon|ah\s+d'accord)\s*[!.?]*$",
            r"^(lol|mdr|ptdr|haha|hehe|😂|😄|🤣)\s*$",
            r"^(test|testing|essai|1\s*2\s*3|ping|pong)\s*$",
        ],
        "Je suis là ! Posez-moi une question sur les documents budgétaires du Sénégal.",
    ),
    # Frustration / insatisfaction
    (
        [
            r"^(nul|nul+e?|mauvais|horrible|catastrophe|déçu|inutile)\b",
        ],
        "Je suis désolé si ma réponse n'était pas satisfaisante. Essayez de reformuler votre question, je ferai de mon mieux pour vous aider.",
    ),
    # Questions existentielles sur l'IA
    (
        [
            r"\b(tu\s+(penses|ressens|aimes|détestes|dors|manges|rêves))\b",
            r"\b(t'as\s+(des\s+)?(sentiments|émotions|conscience))\b",
            r"\b(es[\s-]tu\s+(conscient|vivant|intelligent|doué))\b",
        ],
        "Je suis un assistant IA, je n'ai pas de sentiments ni de conscience. Mais je suis très efficace pour analyser les documents budgétaires du Sénégal !",
    ),
]

# Pré-compilation de tous les patterns avec leur réponse associée
_COMPILED_GROUPS = [
    ([re.compile(p, re.IGNORECASE) for p in patterns], response)
    for patterns, response in _PATTERN_GROUPS
]


def detect_small_talk(query: str) -> Tuple[bool, str]:
    """
    Détecte si la requête est du small talk et retourne une réponse directe adaptée.

    Returns:
        (is_small_talk, response) — si is_small_talk est True, utiliser response directement
        sans passer par le pipeline RAG.
    """
    q = query.strip()
    if not q:
        return True, "Bonjour ! Posez-moi une question sur les documents budgétaires du Sénégal."

    for compiled_patterns, response in _COMPILED_GROUPS:
        for pattern in compiled_patterns:
            if pattern.search(q):
                return True, response

    return False, ""
