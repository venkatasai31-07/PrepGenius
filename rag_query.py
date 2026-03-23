from endee import Endee
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

client = Endee()
model = SentenceTransformer("all-MiniLM-L6-v2")
INDEX_NAME = "prepgenius"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)

def search_endee(query, top_k=3):
    index = client.get_index(name=INDEX_NAME)
    embedding = model.encode(query).tolist()
    results = index.query(vector=embedding, top_k=top_k)
    return [r["meta"]["text"] for r in results]

def generate_answer(query, context_chunks):
    context = "\n".join(context_chunks)
    prompt = f"""You are PrepGenius, an AI study assistant.
Use the following study material to answer the student's question.

Study Material:
{context}

Student Question: {query}

Give a clear and helpful answer:"""
    response = gemini_client.models.generate_content(
    model="gemini-2.0-flash",
    contents=prompt
)
    return response.text

def ask(query):
    print(f"\n🔍 Searching for: {query}")
    chunks = search_endee(query)
    print(f"📚 Found {len(chunks)} relevant chunks")
    answer = generate_answer(query, chunks)
    return answer

if __name__ == "__main__":
    q = input("Ask PrepGenius: ")
    print("\n💡 Answer:", ask(q))