from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import DATA_DIR, VECTOR_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP


def load_all_documents():
    if not DATA_DIR.exists():
        raise RuntimeError(f"数据目录不存在: {DATA_DIR}")

    docs = []
    for path in DATA_DIR.rglob("*"):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix in [".txt", ".md"]:
            loader = TextLoader(str(path), encoding="utf-8")
        elif suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix in [".docx", ".doc"]:
            loader = Docx2txtLoader(str(path))
        else:
            continue

        file_docs = loader.load()
        for d in file_docs:
            d.metadata.setdefault("source", str(path))
        docs.extend(file_docs)

    return docs


def build_vector_store():
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_all_documents()
    if not docs:
        raise RuntimeError("data 目录中没有可用文件")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    split_docs = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectordb = FAISS.from_documents(split_docs, embeddings)
    vectordb.save_local(str(VECTOR_DIR))


if __name__ == "__main__":
    build_vector_store()