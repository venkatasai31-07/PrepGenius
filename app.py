from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from rag_query import ask
import uvicorn

app = FastAPI(title="PrepGenius - AI Study Assistant")

class Question(BaseModel):
    query: str

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
        <body style="font-family:Arial; max-width:600px; margin:50px auto; text-align:center">
            <h1>🎓 PrepGenius</h1>
            <p>RAG-Based AI Study Assistant powered by Endee Vector Database</p>
            <p>Use POST /ask with JSON: {"query": "your question"}</p>
            <a href="/docs">📖 Click here to test the API</a>
        </body>
    </html>
    """

@app.post("/ask")
def answer_question(q: Question):
    answer = ask(q.query)
    return {"question": q.query, "answer": answer}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)