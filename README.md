# Q&A Chatbot Using OpenAI API

An open-source, retrieval-augmented Q&A chatbot that grounds answers in your own documents. The project demonstrates how to combine document parsing, embeddings, vector search, and GPT models inside a lightweight Streamlit interface and Typer-powered CLI.

## Key Features
- Document ingestion pipeline with PDF, DOCX, Markdown, and plain text support
- Deterministic text chunking with adjustable overlap to preserve context
- Local JSON-based vector store for simple demos and teaching environments
- OpenAI embeddings + chat completions for answer generation with citations
- Streamlit web UI for conversational querying
- Fully open-source with MIT license, contribution guide, and code-of-conduct

## Quick Start
Requires **Python 3.11 or newer** (check with `python3 --version`) and an [OpenAI API key](https://platform.openai.com/api-keys).

1. **Clone and install dependencies**
   ```bash
   git clone https://github.com/pranjulya/Q-A-Chatbot-Using-OpenAI-API.git
   cd Q-A-Chatbot-Using-OpenAI-API
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   # optional: pip install -e ".[test]"  (installs the packages + a `qa-ingest` command)
   ```
   `requirements.txt` pins the versions this project is tested with.
2. **Configure environment variables**
   ```bash
   cp configs/settings.example.env .env
   # edit .env and replace the placeholder with your real OPENAI_API_KEY (required)
   ```
   | Variable | Required | Default | Used for |
   | --- | --- | --- | --- |
   | `OPENAI_API_KEY` | yes | – | All OpenAI calls |
   | `CHAT_MODEL` | no | `gpt-6-luna` | Answer generation (and re-ranking) |
   | `EMBEDDING_MODEL` | no | `text-embedding-3-small` | Embeddings |

   The Streamlit sidebar fields and `--embedding-model` override the two model variables. If the key is missing or still the `sk-your-key` placeholder, the ingest command exits with a message that says so and the app shows the same message.
3. **Load documents and build the vector store**
   ```bash
   # data/raw/sample.md is included, so this works as-is; add your own .txt/.md/.pdf/.docx files too
   python3 -m scripts.ingest run data/raw --output data/processed/index.json
   # equivalent: python3 scripts/ingest.py run data/raw --output data/processed/index.json
   ```
   The generated `data/processed/index.json` is gitignored.
4. **Launch the Streamlit app**
   ```bash
   streamlit run app/main.py --server.address 127.0.0.1
   ```
   Then open <http://localhost:8501>. The first time Streamlit runs on a machine it asks for an optional email address; press Enter to skip. Streamlit listens on all network interfaces by default and this app has no login, so keep `--server.address 127.0.0.1` unless you mean to share it.

## Usage
- Point the chatbot at a folder of course notes, handbooks, or knowledge base articles, then ingest them with `python3 -m scripts.ingest run …`.
- Or skip the CLI: use **Upload documents** in the Streamlit sidebar to process files in memory for the current session.
- Re-run ingest whenever on-disk documents change.
- In the Streamlit sidebar, configure embedding/chat models, the number of context chunks, and optionally **Enable Re-ranking**.
- Answers cite their source files. When context is insufficient, the model is instructed to acknowledge uncertainty.

## Project Structure
```
.
├── .github/workflows/     # CI (pytest on Python 3.11-3.13)
│   └── ci.yml
├── app/                   # Streamlit UI
│   ├── __init__.py
│   └── main.py
├── configs/               # Environment templates
│   └── settings.example.env
├── data/
│   ├── raw/               # your source documents (sample.md included)
│   └── processed/         # generated vector store (gitignored)
├── ingestion/             # Loaders and chunking utilities
│   ├── chunker.py
│   └── loaders.py
├── llm/                   # Prompt orchestration
│   └── qa_chain.py
├── retrieval/             # OpenAI client/settings, embeddings, vector store
│   ├── embeddings.py
│   ├── openai_client.py
│   └── store.py
├── scripts/               # CLI entry points
│   └── ingest.py
├── tests/                 # Pytest-based tests (no API key or network needed)
│   ├── test_app.py
│   ├── test_chunker.py
│   ├── test_ingest_cli.py
│   ├── test_openai_client.py
│   └── test_store.py
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── LICENSE (MIT)
├── README.md
├── pyproject.toml         # packaging + pytest config (pythonpath = ["."])
└── requirements.txt
```

## Learning Roadmap
The repository doubles as a companion curriculum. Suggested topics for students:

1. **Python Foundations** – Control flow, functions, comprehensions, virtual environments, file I/O, logging.
2. **Environment & Tooling** – Git/GitHub workflow, `.env` management, dependency handling.
3. **Semantic Search & Embeddings** – Concept of vector similarity, OpenAI embedding APIs, vector store design.
4. **Prompting & LLMs** – System/user messages, grounding answers, limiting hallucinations, prompt engineering.
5. **Document Ingestion** – Parsing PDFs/DOCX/Markdown, cleaning text, chunk sizing, metadata for citations.
6. **Web Apps** – Streamlit layout/components, handling uploads, rendering chat-style responses.
7. **Deployment & Ops** – Packaging with Docker (optional), hosting on Render/Railway, managing secrets, logging.
8. **Responsible AI** – Usage policies, moderation, refusal behavior, evaluation of answer quality.

## Testing
Run the fast unit tests from the repo root with:
```bash
python3 -m pytest            # or just: pytest (inside the activated venv)
```
`pyproject.toml` puts the repo root on the import path for pytest, so no `PYTHONPATH` is needed. Tests cover core utilities (chunking, vector-store retrieval), the ingest CLI, the missing-API-key message, and the Streamlit app (all with fakes, so no API key or network is needed). The same command runs in CI on Python 3.11, 3.12 and 3.13. Expand the tests as the project grows.

## Contributing
Contributions from students and educators are welcome! Please read `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` before opening an issue or pull request.

## License
Released under the MIT License. See `LICENSE` for details.

## Acknowledgements
- [OpenAI API Documentation](https://platform.openai.com/docs)
- [OpenAI Cookbook](https://github.com/openai/openai-cookbook)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Typer Documentation](https://typer.tiangolo.com/)
