from fastapi import FastAPI, HTTPException
from schemas import QueryRequest, QueryResponse, IngestRequest
from service.rag_service import rag_pipeline
from dotenv import load_dotenv
from service.ingest import process_document

load_dotenv()

from config.config import load_config
config = load_config()
DEFAULT_FILE_PATH = config['data']['input_path']

app = FastAPI(title = "RAG API")

@app.get("/")
def home():
    return {"message" : "Multimodal RAG using FastAPI."}

memory_store = {}
@app.post("/query", response_model= QueryResponse)
def query_rag(request: QueryRequest):
    try:
        session_id = request.session_id
        if session_id not in memory_store:
            memory_store[session_id] = []
        history = memory_store[session_id]
        
        answer, sources = rag_pipeline(request.query, history)
        print("History", history)
        history.append((request.query, answer))
        
        return QueryResponse(
            answer = answer,
            sources = sources
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post('/ingest')
def ingest_documents(request_file_path: IngestRequest):
    file_path_ = request_file_path.file_path or DEFAULT_FILE_PATH
    try:
        process_document(file_path_)
        return {'message' : f"Document Ingested from {file_path_} correctly"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))