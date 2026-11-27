
from typing import Optional

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=5000)
    session_id: Optional[str] = None


class Source(BaseModel):
    title: str
    url: str
    snippet: Optional[str] = None


class ResearchResponse(BaseModel):
    status: str
    query: str
    answer: str
    sources: list[Source] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
