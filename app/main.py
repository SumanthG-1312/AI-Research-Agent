
from fastapi import FastAPI, HTTPException

from app.schemas.research import (
    ResearchRequest,
    ResearchResponse,
    Source
)
from app.agents.research_graph import run_research
from app.core.config import settings


app = FastAPI(
    title="AI Research Agent",
    description="An AI-powered web research assistant",
    version="0.1.0"
)


@app.get("/api/v1/health")
async def health_check():
    return {
        "status": "healthy",
        "application": "AI Research Agent",
        "version": "0.1.0"
    }


@app.post(
    "/api/v1/research",
    response_model=ResearchResponse
)
async def research(request: ResearchRequest):

    if not settings.GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GROQ API key is not configured."
        )

    try:
        result = run_research(request.query)

        sources = []

        for item in result["sources"]:
            if item.get("url"):
                sources.append(
                    Source(
                        title=item.get("title") or "Untitled",
                        url=item["url"],
                        snippet=item.get("snippet")
                    )
                )

        return ResearchResponse(
            status="completed",
            query=request.query,
            answer=result["answer"],
            sources=sources,
            tools_called=result["tools_called"]
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Research workflow failed: {str(error)}"
        ) from error
