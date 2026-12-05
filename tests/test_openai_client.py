"""Key handling and model settings (no network calls)."""
import pytest
from typer.testing import CliRunner

from llm.qa_chain import QaChain
from retrieval.embeddings import OpenAIEmbedder
from retrieval.openai_client import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    MissingApiKeyError,
    default_chat_model,
    default_embedding_model,
    get_openai_client,
)
from retrieval.store import LocalVectorStore
from scripts import ingest


@pytest.mark.parametrize("value", [None, "", "   ", "sk-your-key"])
def test_missing_or_placeholder_key_raises_clear_error(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", value)

    with pytest.raises(MissingApiKeyError) as exc_info:
        get_openai_client()

    assert "OPENAI_API_KEY" in str(exc_info.value)
    assert "settings.example.env" in str(exc_info.value)


def test_embedder_and_chain_use_the_same_key_check(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-your-key")
    with pytest.raises(MissingApiKeyError):
        OpenAIEmbedder()
    with pytest.raises(MissingApiKeyError):
        QaChain(vector_store=LocalVectorStore(), embedder=object())


def test_real_looking_key_builds_a_client_without_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-1234")
    assert get_openai_client().api_key == "sk-test-1234"


def test_model_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv("CHAT_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert default_chat_model() == DEFAULT_CHAT_MODEL == "gpt-6-luna"
    assert default_embedding_model() == DEFAULT_EMBEDDING_MODEL

    monkeypatch.setenv("CHAT_MODEL", "my-chat-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "my-embedding-model")
    assert default_chat_model() == "my-chat-model"
    assert default_embedding_model() == "my-embedding-model"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-1234")
    assert OpenAIEmbedder().model == "my-embedding-model"
    chain = QaChain(vector_store=LocalVectorStore(), embedder=object())
    assert chain.chat_model == "my-chat-model"
    assert QaChain(LocalVectorStore(), object(), chat_model="explicit").chat_model == "explicit"


def test_ingest_cli_prints_friendly_message_for_placeholder_key(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "notes.txt").write_text("alpha beta gamma delta " * 20)
    monkeypatch.setattr(ingest, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-your-key")

    result = CliRunner().invoke(ingest.app, ["run", str(raw), "--output", str(tmp_path / "i.json")])

    assert result.exit_code == 1
    assert "OPENAI_API_KEY is not set" in result.output
    assert "Traceback" not in result.output
    assert not (tmp_path / "i.json").exists()


class _FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = type("Message", (), {"content": " an answer "})()
        return type("Response", (), {"choices": [type("Choice", (), {"message": message})()]})()


class _FakeEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]


def test_chat_calls_omit_temperature_so_reasoning_models_accept_them(monkeypatch):
    # gpt-6 models reject `temperature` unless reasoning_effort is "none".
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-1234")
    store = LocalVectorStore()
    store.add("Paris is in France.", [1.0, 0.0], {"source": "a.txt", "name": "a.txt"})
    chain = QaChain(store, _FakeEmbedder())
    completions = _FakeCompletions()
    chain.client = type("Client", (), {"chat": type("Chat", (), {"completions": completions})()})()

    result = chain.ask("Where is Paris?")

    assert result.answer == "an answer"
    assert completions.calls[0]["model"] == "gpt-6-luna"
    assert all("temperature" not in call for call in completions.calls)
