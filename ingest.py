from endee import Endee, Precision
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import os

load_dotenv()

client = Endee()
model = SentenceTransformer("all-MiniLM-L6-v2")
INDEX_NAME = "prepgenius"

def create_index():
    try:
        client.create_index(
            name=INDEX_NAME,
            dimension=384,
            space_type="cosine",
            precision=Precision.INT8
        )
        print("✅ Index created!")
    except Exception as e:
        print(f"Index may already exist: {e}")

def load_documents(filepath):
    with open(filepath, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def ingest_documents(docs):
    index = client.get_index(name=INDEX_NAME)
    vectors = []
    for i, doc in enumerate(docs):
        embedding = model.encode(doc).tolist()
        vectors.append({
            "id": str(i),
            "vector": embedding,
            "meta": {"text": doc}
        })
    index.upsert(vectors)
    print(f"✅ Inserted {len(vectors)} documents!")

if __name__ == "__main__":
    create_index()
    docs = load_documents("data/study_material.txt")
    ingest_documents(docs)
    print("✅ Ingestion complete!")