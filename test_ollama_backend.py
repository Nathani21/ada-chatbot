from ollama_backend import KEEP_ALIVE, OllamaChat, OllamaEmbedder, document_prompt, query_prompt
from quotes_core import Card

CARD = Card("a.docx", "Doc", 1, "Pause", "Breathe first.")


class FakeClient:
    """Stands in for ollama.Client; never touches the network."""

    def __init__(self):
        self.calls = []

    def embed(self, model, input):
        self.calls.append((model, input))
        count = len(input) if isinstance(input, list) else 1
        return {"embeddings": [[0.5, 0.5]] * count}

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"message": {"content": '{"picks": []}'}}


def make_embedder():
    embedder = OllamaEmbedder("test-model")
    embedder.client = FakeClient()
    return embedder


def test_prompts_follow_the_retrieval_format():
    assert document_prompt(CARD) == "title: Pause | text: Breathe first."
    assert query_prompt("I feel stuck") == "task: search result | query: I feel stuck"


def test_embed_documents_sends_one_batch():
    embedder = make_embedder()
    vectors = embedder.embed_documents([CARD, CARD])
    assert vectors == [[0.5, 0.5], [0.5, 0.5]]
    assert embedder.client.calls == [("test-model", [document_prompt(CARD)] * 2)]


def test_embed_query_returns_one_vector():
    embedder = make_embedder()
    assert embedder.embed_query("tired") == [0.5, 0.5]
    assert embedder.client.calls == [("test-model", query_prompt("tired"))]


def test_name_includes_model_and_prompt_version():
    assert OllamaEmbedder("test-model").name == "test-model|retrieval-prompts-v1"


def test_chat_sends_schema_at_temperature_zero_without_thinking():
    chat = OllamaChat("chat-model")
    chat.client = FakeClient()
    messages = [{"role": "user", "content": "hi"}]

    assert chat(messages, {"type": "object"}) == '{"picks": []}'
    assert chat.client.calls == [{
        "model": "chat-model",
        "messages": messages,
        "format": {"type": "object"},
        "options": {"temperature": 0},
        "think": False,
        "keep_alive": KEEP_ALIVE,
    }]


def test_warm_up_loads_the_model_with_no_messages():
    chat = OllamaChat("chat-model")
    chat.client = FakeClient()

    chat.warm_up()

    assert chat.client.calls == [
        {"model": "chat-model", "messages": [], "keep_alive": KEEP_ALIVE}
    ]