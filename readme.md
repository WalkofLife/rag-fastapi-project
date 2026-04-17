# Project Structure

rag_app/
│
├── app.py                # FastAPI entry
├── schemas.py           # Pydantic models
├── config.py            # settings (optional but good)
│
├── service/
│   ├── rag_service.py   # main pipeline
│   ├── retriever.py     # vector DB + retriever
│   ├── ingest.py        # your existing pipeline
│
├── db/
│   └── chroma_db/       # persisted vector DB


