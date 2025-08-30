from fastapi import FastAPI
from app.routes import router

app = FastAPI(title="Marksheet Extractor API", version="0.1.0")
app.include_router(router, prefix="/api")

@app.get("/")
async def root():
    return {"message": "Marksheet Extraction API running. Use /docs to upload."}
