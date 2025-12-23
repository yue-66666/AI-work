import warnings
import logging

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatZhipuAI
from langchain_core.prompts import PromptTemplate
from langchain_core._api.deprecation import LangChainDeprecationWarning

from config import (
    VECTOR_DIR,
    EMBEDDING_MODEL,
    TOP_K,
    ZHIPU_API_KEY,
    ZHIPU_MODEL,
)

warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


def init_system():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectordb = FAISS.load_local(
        str(VECTOR_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "你是一个个人知识库问答助手，只能依据给定的【资料】回答问题。\n"
            "如果资料中没有答案，就回答：\"我在你的知识库里没有找到相关信息。\"\n\n"
            "【资料】:\n{context}\n\n"
            "【问题】:{question}\n\n"
            "请用简洁、准确的中文回答："
        ),
    )

    llm = ChatZhipuAI(
        api_key=ZHIPU_API_KEY,
        model=ZHIPU_MODEL,
        temperature=0.1,
    )

    return vectordb, llm, prompt


def chat_cli():
    vectordb, llm, prompt = init_system()
    print("个人知识库问答系统（CLI）\n")

    while True:
        question = input("你：").strip()
        if not question:
            break

        docs = vectordb.similarity_search(question, k=TOP_K)

        if docs:
            print("（检索到以下片段）")
            for i, doc in enumerate(docs, 1):
                preview = doc.page_content[:120].replace("\n", " ")
                print(f"{i}. 内容: {preview}")
        else:
            print("（知识库中没有检索到相关片段）")

        context = "\n\n".join(doc.page_content for doc in docs)
        final_prompt = prompt.format(context=context, question=question)

        resp = llm.invoke(final_prompt)
        answer = getattr(resp, "content", str(resp))

        print("助理：", answer, "\n")


if __name__ == "__main__":
    chat_cli()