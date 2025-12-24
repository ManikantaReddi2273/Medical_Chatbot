import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

INDEX_NAME = "medical-chatbot-384"   # MUST match Pinecone dashboard
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def retrieve_documents(query: str, top_k: int = 3):
    # 🔑 Initialize Pinecone client (NEW API)
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(INDEX_NAME)

    # 🔢 Embedding model (same as ingestion)
    embeddings = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    query_vector = embeddings.embed_query(query)

    # Debugging: Print query vector
    print("\n🔍 Query Vector:", query_vector)

    # 🔍 Query Pinecone
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )

    # Debugging: Print raw results
    print("\n🔍 Raw Results:", results)

    print("\n🔍 Search Results:\n")
    for i, match in enumerate(results.get("matches", []), start=1):
        print(f"Result {i}")
        print(f"Score : {match.get('score')}")
        print(f"Source: {match.get('metadata', {}).get('source', 'N/A')}")
        print(f"Page  : {match.get('metadata', {}).get('page', 'N/A')}")
        print("-" * 40)


if __name__ == "__main__":
    retrieve_documents("What is diabetes?")
