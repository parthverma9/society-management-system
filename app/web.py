"""Serves the simple web page at http://127.0.0.1:8000/"""
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()

# Finds static/index.html next to the app folder, wherever the server is started from
INDEX_FILE = Path(__file__).resolve().parent.parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX_FILE)