import os
from pathlib import Path
from dotenv import load_dotenv

from pinecone import Pinecone
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# ---------------- CONFIG ----------------
PDF_PATH = Path("data/medical_books/book.pdf")
INDEX_NAME = "medical-chatbot-384"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
BATCH_SIZE = 100
# ----------------------------------------


def load_medical_pdf():
    loader = PyPDFLoader(str(PDF_PATH))
    docs = loader.load()

    print(f"📄 Loaded {len(docs)} pages")
    print("📑 Sample text:\n", docs[0].page_content[:400])

    return docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    print(f"✂️ Created {len(chunks)} chunks")
    return chunks


from pinecone import Pinecone, ServerlessSpec

def get_pinecone_index():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    existing_indexes = [idx["name"] for idx in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        print("🆕 Creating Pinecone index...")

        pc.create_index(
            name=INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"   # ✅ change only if your Pinecone account uses another region
            )
        )

        print("✅ Pinecone index created")

    return pc.Index(INDEX_NAME)



def upload_to_pinecone(chunks):
    index = get_pinecone_index()

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    print("🧠 Generating embeddings...")
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    print("⬆️ Uploading vectors to Pinecone...")

    pinecone_vectors = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        pinecone_vectors.append({
            "id": f"chunk-{i}",
            "values": vector,
            "metadata": {
                "text": chunk.page_content,   # ⭐ REQUIRED for LCEL
                "page": chunk.metadata.get("page"),
                "source": chunk.metadata.get("source")
            }
        })

    for i in range(0, len(pinecone_vectors), BATCH_SIZE):
        index.upsert(vectors=pinecone_vectors[i:i + BATCH_SIZE])
        print(f"✅ Uploaded {min(i+BATCH_SIZE, len(pinecone_vectors))}/{len(pinecone_vectors)}")

    print("🎉 All vectors uploaded successfully!")


if __name__ == "__main__":
    documents = load_medical_pdf()
    chunks = chunk_documents(documents)
    upload_to_pinecone(chunks)
