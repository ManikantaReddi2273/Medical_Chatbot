import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INDEX_NAME = "medical-chatbot-384"  # recommended naming
DIMENSION = 384

def create_pinecone_index():
    pc = Pinecone(
        api_key=os.getenv("PINECONE_API_KEY")
    )

    existing_indexes = pc.list_indexes().names()

    if INDEX_NAME not in existing_indexes:
        print("🆕 Creating Pinecone index...")

        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"  # free-tier supported region
            )
        )

        print("✅ Pinecone index created")
    else:
        print("ℹ️ Pinecone index already exists")

if __name__ == "__main__":
    create_pinecone_index()
