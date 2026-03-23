# 🎓 PrepGenius – RAG-Based AI Study Assistant

## Problem Statement
Students struggle to quickly find accurate answers from large volumes of study material.

## Solution
PrepGenius uses RAG (Retrieval Augmented Generation) with **Endee** as the vector database to semantically search study notes and generate accurate, context-aware answers using Gemini AI.

## How Endee is Used
- Endee stores 384-dimension vector embeddings of study material
- On each query, semantic search is performed via Endee Python SDK
- Top matching chunks are retrieved and passed to Gemini AI as context

## System Design
```
Student Question → SentenceTransformer Embedding → Endee Vector Search → Top-K Chunks → Gemini AI → Answer
```

## Tech Stack
- **Vector Database**: Endee (via Docker)
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
- **LLM**: Google Gemini AI
- **API**: FastAPI + Uvicorn

## Setup Instructions
1. Run Endee: `docker run -d -p 8080:8080 endeeio/endee-server:latest`
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Gemini API key to `.env`
4. Ingest data: `python ingest.py`
5. Start app: `uvicorn app:app --reload`
6. Open: `http://localhost:8000/docs`