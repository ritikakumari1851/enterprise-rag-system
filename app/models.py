from typing import List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(
        ..., 
        description="The query question from the user", 
        examples=["What is the company policy on remote work?"]
    )


class SourceDocument(BaseModel):
    source_file: str = Field(..., description="The name of the source file")
    page_number: Optional[int] = Field(None, description="The page number where the context was found (if applicable)")
    snippet: str = Field(..., description="The text chunk snippet used as context")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="The generated answer from the LLM based strictly on the context")
    sources: List[SourceDocument] = Field(default=[], description="The source files and page numbers that provided the context")


class IngestResponse(BaseModel):
    status: str = Field(..., description="The status of the ingestion process")
    files_processed: List[str] = Field(default=[], description="List of files processed during ingestion")
    chunks_created: int = Field(..., description="Number of text chunks inserted into the vector store")
