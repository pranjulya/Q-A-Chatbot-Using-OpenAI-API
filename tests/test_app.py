"""Streamlit app behaviour that needs no API key or network."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app.main as app_main

APP_FILE = str(Path(app_main.__file__))


class _FakeEmbedder:
    def __init__(self, model=None):
        self.model = model

    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]


class _FakeUpload:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    """Run from an empty directory with a placeholder key, as after `cp settings.example.env .env`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-your-key")
    monkeypatch.setattr(app_main, "load_dotenv", lambda *a, **k: None)
    return tmp_path


def test_missing_index_warning_shows_the_working_ingest_command(isolated_cwd):
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()

    assert not at.exception
    assert len(at.warning) == 1
    assert "python3 -m scripts.ingest run data/raw --output data/processed/index.json" in at.warning[0].value


def test_placeholder_key_shows_setup_message_not_a_vector_store_error(isolated_cwd):
    index = isolated_cwd / "data" / "processed" / "index.json"
    index.parent.mkdir(parents=True)
    index.write_text(
        json.dumps({"records": [{"text": "hi", "embedding": [1.0, 0.0], "metadata": {"name": "a.txt"}}]})
    )

    at = AppTest.from_file(APP_FILE, default_timeout=15).run()

    assert not at.exception
    assert len(at.error) == 1
    assert "OPENAI_API_KEY is not set" in at.error[0].value
    assert "Failed to load vector store" not in at.error[0].value


def test_uploaded_chunks_carry_name_and_chunk_index_for_citations(monkeypatch):
    monkeypatch.setattr(app_main, "OpenAIEmbedder", _FakeEmbedder)
    text = " ".join(f"word{i}" for i in range(60)).encode()

    # __wrapped__ skips st.cache_data so tests don't share cached results.
    store = app_main.process_uploaded_files.__wrapped__(
        [_FakeUpload("notes.txt", text)], embedding_model="fake", chunk_size=30, overlap=5
    )

    records = store._records
    assert len(records) >= 2
    assert [r.metadata["name"] for r in records] == ["notes.txt"] * len(records)
    assert [r.metadata["source"] for r in records] == ["notes.txt"] * len(records)
    assert [r.metadata["chunk_index"] for r in records] == [str(i) for i in range(len(records))]
