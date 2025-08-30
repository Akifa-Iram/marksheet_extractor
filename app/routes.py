from fastapi import APIRouter, File, UploadFile, HTTPException
from app.extractor import process_file

router = APIRouter()

@router.post("/extract")
async def extract_marksheet(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(400, "file required")
    try:
        result = await process_file(file)
        return {"extracted_data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
