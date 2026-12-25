# ragging

A chatbot that answers questions about my work experience with retrieval-augmented generation (RAG). Ollama serves `nomic-embed-text` for the embeddings on my own machine. The answers come from `gpt-5.4-mini` in Microsoft Foundry (Azure), or from `qwen3:4b-instruct` in Ollama. I built it to learn the steps of a RAG pipeline on a corpus of several files.

## Pipeline

1. - `indexing.py` reads every markdown file in `docs/`, one per place where I gained experience
   - splits each file into chunks at its `#`, `##` and `###` headings
   - gives each chunk its file's frontmatter and a `chunk_id`: the file name plus the heading path
   - embeds the chunk ID and text of each chunk with `nomic-embed-text`
   - saves the chunks and their vectors to `index/chunks.parquet`
2. - `chatbot.py` loads the index and embeds the question
   - takes the `K_PROMPT` chunks with the highest cosine similarity
   - asks the chat model to answer from those chunks
3. - `evaluate_retrieval.py` runs the labelled questions in `eval/questions.csv` through the retrieval step
   - scores each question on hit@k, recall@k and the rank of the first expected chunk
4. - `evaluate_generation.py` answers the same questions with the chat model
   - asks you for a verdict on each new answer: correct, partial, wrong or invented
   - compares the verdicts with whether retrieval found an expected chunk

## Code structure

Each file imports only from files on a lower level:

| level | file | holds |
|---|---|---|
| 0 | `config.py` | paths from the repo root, the chat provider, the Ollama and Azure addresses, model names and prefixes, timeouts, batch size, `K_PROMPT` |
| 1 | `util.py` | logging setup, list handling for parquet cells |
| 1 | `embedding.py` | the model calls: `embed_documents` and `embed_query` (Ollama), `ask_llm` (Azure or Ollama) |
| 2 | `retrieval.py` | `VectorStore`: the chunks and their vector matrix, with `from_file` and `retrieve` |
| 2 | `questions.py` | `load_questions`, `validate_chunk_ids` |
| 3 | `generation.py` | the system prompt, `build_prompt`, `answer` |
| 4 | `indexing.py`, `chatbot.py`, `evaluate_retrieval.py`, `evaluate_generation.py` | the scripts you run |

The scripts don't import from each other. `chatbot.py` and both evaluation scripts load the index once with `VectorStore.from_file`.

## Data

`docs/` holds one markdown file per place of experience. Each file starts with frontmatter: `source` and `type` always, `organisation`, `role` and `period` where they apply. Each `##` or `###` section covers one topic and names its place, so a chunk makes sense on its own.

```
docs/*.md               the knowledge files
index/chunks.parquet    one row per chunk: chunk_id, file, frontmatter, heading_path, text, embed_text, embedding
eval/questions.csv      question, type, origin, expected_chunk_ids (separated by |)
eval/answers.jsonl      stored answers, reused while the model, temperature and prompts stay the same
eval/verdicts.jsonl     your verdict per question and answer
eval/results/           one parquet file per evaluation run
logs/                   one log file per run
```

`index/` and `logs/` stay out of the repo (see `.gitignore`). `indexing.py` rebuilds the index. The parquet file stores the name of the embedding model in its metadata, and `VectorStore.from_file` refuses an index built with another model.

## Setup

Python 3.15, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com):

```
uv sync
ollama pull nomic-embed-text
```

`CHAT_PROVIDER` in `config.py` selects the chat model.

**`'azure'`** needs a Foundry resource with a deployed chat model, the role Cognitive Services OpenAI User on that resource, and the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli). Set `AZURE_ENDPOINT` and `AZURE_DEPLOYMENT` in `config.py`, then log in:

```
az login
```

The code uses that login through Entra ID, so it needs no API key.

**`'ollama'`** needs the local chat model:

```
ollama pull qwen3:4b-instruct
```

## Running

Paths start from the repo root, so the scripts run from any folder.

```
uv run indexing.py               # build index/chunks.parquet from docs/
uv run chatbot.py                # answer the test questions in the main block
uv run evaluate_retrieval.py     # score retrieval on eval/questions.csv
uv run evaluate_generation.py    # answer the questions and ask for verdicts
```

## Limitations

- Realstats holds 25 of the 47 chunks, so broad questions tend to retrieve Realstats chunks over the other files.
- Every question gets `K_PROMPT` chunks, relevant or not. The prompt tells the model to say it doesn't know when the chunks don't answer the question.
- `nomic-embed-text` is trained mostly on English, so Dutch questions retrieve worse against the English documents.
