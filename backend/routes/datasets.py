from fastapi import APIRouter, Depends, HTTPException, UploadFile

from backend.deps import get_service
from backend.schemas.models import DatasetOut
from src.config import settings
from src.data_intelligence.loader import DatasetLoadError
from src.service import ResearchService

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.post("", response_model=DatasetOut)
async def upload(file: UploadFile, svc: ResearchService = Depends(get_service)):
    content = await file.read(settings.max_upload_bytes + 1)  # never buffer more than the limit
    try:
        return svc.upload_dataset(content, file.filename or "upload")
    except DatasetLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("", response_model=list[DatasetOut])
def list_datasets(svc: ResearchService = Depends(get_service)):
    return svc.store.list_datasets()


@router.get("/{dataset_id}/quality")
def quality(dataset_id: int, svc: ResearchService = Depends(get_service)):
    d = svc.store.get_dataset(dataset_id)
    if not d:
        raise HTTPException(404, "Dataset not found")
    return d["quality"]
