"""Small informational endpoints."""

from fastapi import APIRouter

from app.lib.languages import language_options

router = APIRouter()


@router.get("/languages")
async def list_languages():
    """Languages for the upload form and the summary-translation menu (Indian languages first)."""
    return {"languages": language_options()}
