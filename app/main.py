
import logging

from fastapi import FastAPI, HTTPException

from app.schemas.research import ResearchRequest, ResearchResponse, Source
from app.agents.research_graph import run_research
from app.core.config import settings


logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Research Agent",
    description="An AI-powered web research assistant",
    version="0.2.0",
)


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "application": "AI Research Agent",
        "version": "0.2.0",
    }


@app.post("/api/v1/research", response_model=ResearchResponse)
def research(request: ResearchRequest):
    if not settings.GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GROQ API key is not configured.",
        )

    try:
        result = run_research(request.query)

        sources = [
            Source(
                title=item.get("title") or "Untitled",
                url=item["url"],
                snippet=item.get("snippet"),
            )
            for item in result.get("sources", [])
            if item.get("url")
        ]

        return ResearchResponse(
            status="completed",
            query=request.query,
            answer=result.get("answer", ""),
            sources=sources,
            tools_called=result.get("tools_called", []),
        )

    except Exception:
        logger.exception("Research workflow failed")
        raise HTTPException(
            status_code=500,
            detail="Research workflow failed. Check the server logs.",
        )
