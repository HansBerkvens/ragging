from pathlib import Path

# Directories
PATH = Path(__file__).resolve().parent
DOCS = PATH / 'docs'
LOGS = PATH / 'logs'
INDEX = PATH / 'index'
EVAL = PATH / 'eval'
INDEX_FILE = INDEX / 'chunks.parquet'
QUESTIONS_FILE = EVAL / 'questions.csv'
ANSWERS_FILE = EVAL / 'answers.jsonl'
VERDICTS_FILE = EVAL / 'verdicts.jsonl'

# LLM and embedding
OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"
EMBED_TIMEOUT = 60  # seconds; a batch of 16 takes about 3 s on this machine
CHAT_TIMEOUT = 180  # seconds; a 150-word answer took 40 s, 21 s of it loading the model

EMBED_DOCUMENTS_PREFIX = 'search_document: '
EMBED_QUERY_PREFIX = 'search_query: '
BATCH_SIZE = 16
N_EMBEDDING_COLUMNS = 768
MODEL_TEMPERATURE = 0

K_PROMPT = 5
