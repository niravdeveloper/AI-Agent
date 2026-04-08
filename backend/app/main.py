from fastapi import FastAPI
from app.api.routes import router
from app.services.rag_pipeline import rag_pipeline

app = FastAPI(title="Healthcare Policy AI Assistant")

app.include_router(router)

@app.on_event("startup")
def startup_event():
    rag_pipeline.load_vectorstore()

@app.get("/")
def root():
    return {"message": "Healthcare AI Assistant is running"}