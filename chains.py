import os
from dotenv import load_dotenv
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document

from prompts import MEDICAL_QA_PROMPT

load_dotenv()

INDEX_NAME = "medical-chatbot-384"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# 🔹 Convert documents → plain text
def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    # Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)

    # Vector store
    vectorstore = PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings,
        text_key="text"
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # LLM
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-8b-instant",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(MEDICAL_QA_PROMPT)

    # ✅ CORRECT LCEL CHAIN
    rag_chain = (
        {
            # Retriever gets ONLY the question string
            "context": RunnableLambda(lambda x: x["question"])
            | retriever
            | RunnableLambda(format_docs),

            # Prompt inputs
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
