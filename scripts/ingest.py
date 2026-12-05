"""CLI for ingesting documents into the local vector store."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

# Allow running this file directly (e.g. `python scripts/ingest.py run data/raw`) from any directory:
# put the repo root on sys.path so the sibling packages import cleanly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import typer
from dotenv import load_dotenv

from ingestion.chunker import chunk_text
from ingestion.loaders import load_documents_from_directory
from retrieval.embeddings import OpenAIEmbedder, batch_embeddings
from retrieval.openai_client import MissingApiKeyError
from retrieval.store import LocalVectorStore

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def main() -> None:
    """Ingest documents into the local vector store (use the `run` command)."""
    # Having a callback keeps `run` as an explicit subcommand, matching the README
    # (`python -m scripts.ingest run data/raw ...`). Without it Typer collapses a
    # single command and treats "run" as the input directory.


@app.command()
def run(
    input_dir: Path = typer.Argument(..., help="Directory containing source documents."),
    output_path: Path = typer.Option(
        Path("data/processed/index.json"),
        "--output",
        "--output-path",
        "-o",
        help="Path to write the vector store JSON file.",
    ),
    embedding_model: Optional[str] = typer.Option(
        None,
        help="OpenAI embedding model to use. Defaults to $EMBEDDING_MODEL, else text-embedding-3-small.",
    ),
    chunk_size: int = typer.Option(500, help="Number of words per chunk."),
    overlap: int = typer.Option(50, help="Number of overlapping words between chunks."),
    batch_size: int = typer.Option(16, help="Number of chunks to embed per API call."),
) -> None:
    load_dotenv()
    try:
        embedder = OpenAIEmbedder(model=embedding_model)
    except MissingApiKeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    docs = load_documents_from_directory(input_dir)
    typer.echo(f"Loaded {len(docs)} documents from {input_dir}.")

    store = LocalVectorStore()

    total_chunks = 0
    for doc in docs:
        chunks = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            continue
        embeddings = batch_embeddings(embedder, chunks, batch_size=batch_size)
        metadatas = []
        for idx, _chunk in enumerate(chunks):
            metadata = {
                "source": doc.metadata["source"],
                "name": doc.metadata["name"],
                "chunk_index": str(idx),
            }
            metadatas.append(metadata)
        store.add_batch(chunks, embeddings, metadatas)
        total_chunks += len(chunks)
        typer.echo(f"Processed {len(chunks)} chunks from {doc.metadata['name']}.")

    if total_chunks == 0:
        typer.echo("No chunks were generated; nothing to save.")
        raise typer.Exit(code=1)

    store.save(output_path)
    typer.echo(f"Vector store saved to {output_path} with {total_chunks} chunks.")


if __name__ == "__main__":  # pragma: no cover
    app()
