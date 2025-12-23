from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = BASE_DIR / "vector_store"

EMBEDDING_MODEL = "GanymedeNil/text2vec-large-chinese"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 4

ZHIPU_API_KEY = "ef3253f7e659497cae23e6b8292a3ae7.aUJIV2WKutKwgLEl"
ZHIPU_MODEL = "glm-4"

RETURN_SOURCE = True