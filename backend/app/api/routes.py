from fastapi import APIRouter, UploadFile, File
from app.services.rag_pipeline import rag_pipeline
import shutil
import os

router = APIRouter()

UPLOAD_DIR = "data/policies"

@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"message": "File uploaded successfully"}

@router.post("/ingest")
def ingest():
    rag_pipeline.ingest_documents()
    rag_pipeline.load_vectorstore()
    return {"message": "Documents processed successfully"}

@router.post("/ask")
def ask(query: str):
    return rag_pipeline.ask(query)