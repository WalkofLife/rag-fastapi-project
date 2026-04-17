from pydantic import BaseModel,Field
from typing import List, Optional, Annotated

class QueryRequest(BaseModel):
    query: str
    session_id : Annotated[int, Field(gt=0, description="Your Session ID")]
    
class QueryResponse(BaseModel):
    answer: str
    sources: Optional[List[str]] = None
    
class IngestRequest(BaseModel):
    file_path: Optional[str] = None