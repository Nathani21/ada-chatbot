"""Ollama embedder for the quote index.

The only module that talks to Ollama, so everything else can be tested
without it. Needs Ollama running and the model pulled:
    ollama pull embeddinggemma
"""

from __future__ import annotations

import ollama

from quotes_core import Card

DEFAULT_EMBED_MODEL = "embeddinggemma"


def document_prompt(card: Card) -> str:
    """How a card is phrased for EmbeddingGemma's retrieval (document) side."""
    return f"title: {card.title} | text: {card.body}"


def query_prompt(text: str) -> str:
    """How a search is phrased for EmbeddingGemma's retrieval (query) side."""
    return f"task: search result | query: {text}"


class OllamaEmbedder:
    """Embeds cards and searches with a local Ollama model."""

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, host: str | None = None):
        self.model = model
        self.client = ollama.Client(host=host) if host else ollama.Client()
        # Changing the prompt format must rebuild the cache, so it's in the name
        self.name = f"{model}|retrieval-prompts-v1"

    def embed_documents(self, cards: list[Card]) -> list[list[float]]:
        """One vector per card, in order."""
        response = self.client.embed(
            model=self.model, input=[document_prompt(card) for card in cards]
        )
        return [list(vector) for vector in response["embeddings"]]

    def embed_query(self, text: str) -> list[float]:
        """The vector for what the user typed."""
        response = self.client.embed(model=self.model, input=query_prompt(text))
        return list(response["embeddings"][0])
