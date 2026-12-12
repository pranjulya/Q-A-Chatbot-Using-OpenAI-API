# Sample document: how this chatbot works

This file ships with the project so the quickstart works without any setup. Replace it or add your own `.txt`, `.md`, `.pdf` or `.docx` files next to it.

## Ingestion
The ingest command splits each document into chunks of 500 words by default, with a 50-word overlap between neighbouring chunks so context is not lost at the boundaries.

## Retrieval
Every chunk is turned into an embedding with OpenAI's `text-embedding-3-small` model and saved in a local JSON file, `data/processed/index.json`. When you ask a question, the app embeds it and returns the most similar chunks by cosine similarity.

## Answers
The retrieved chunks are sent to the chat model, which answers using only that context and cites the source file name. If the answer is not in the documents, it says it does not know.

Try asking: "How many words are in a chunk by default?" or "Where is the vector store saved?"
