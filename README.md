# RAG prototype

Ask questions about a PDF and get answers from a language model running on your own computer. The answer comes with the PDF pages it was based on, and the model is told to say so when the document doesn't have the answer.

I built this to learn how retrieval-augmented generation (RAG) works. It uses Python, FastAPI, LangChain and Ollama.

## How it works

1. The PDF is split into overlapping chunks, and each chunk remembers its page number.
2. An embedding model turns the chunks into vectors, which are kept in memory.
3. For each question, the three closest chunks are found and given to the chat model.
4. The model answers from those chunks only.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com). The default chat model is about 10 GB; to use a smaller one, change `CHAT_MODEL` in `main.py`.

```bash
ollama pull gemma4
ollama pull embeddinggemma
uv run fastapi dev
```

Open http://localhost:8000/docs to try it, or:

```bash
curl localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How many days of annual leave do new staff get?"}'
```

```json
{"answer": "New staff get 14 days of annual leave a year.", "pages": [2, 3]}
```

| Endpoint | What it does |
|---|---|
| `POST /ask` | Answers a question about the PDF |
| `POST /ask/stream` | The same, sent word by word |
| `POST /summarize-website` | Summarises a web page as JSON (`summary`, `key_points`) |

To use your own PDF, change `PDF_PATH` in `main.py`. The included `samples/handbook.pdf` is about a made-up company.

## Check it

```bash
uv run pytest                 # no Ollama needed
uv run python evaluate.py     # asks the real model six questions with known answers
```

In one run in December 2026 with `gemma4`, all six were correct, including one the handbook doesn't answer. Each took 2 to 18 seconds on a Mac with 24 GB of memory. Six questions on a three-page document is a basic check, not proof of accuracy.

## Limits

- One PDF at a time, and it must contain real text (scanned pages are not read).
- The vectors are rebuilt on every restart.
- `pages` lists every page that was searched for the answer, not only the page with the answer.
- Run it on your own computer only. There is no login, and `/summarize-website` opens any address it is given.
