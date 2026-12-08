from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import HTMLResponse

from backend.deps import get_service
from backend.schemas.models import ResearchRequest, SessionOut
from src.service import ResearchService

router = APIRouter(tags=["research"])


def _run(svc: ResearchService, sid: int) -> None:
    try:
        svc.run_session(sid)
    except Exception:  # already recorded on the session by run_research
        pass


@router.post("/research", response_model=SessionOut, status_code=202)
def start(req: ResearchRequest, bg: BackgroundTasks, svc: ResearchService = Depends(get_service)):
    if not svc.store.get_dataset(req.dataset_id):
        raise HTTPException(404, "Dataset not found")
    try:
        sid = svc.create_session(req.dataset_id, req.objective, req.target, req.budget, req.mode, req.replicate,
                                 req.allow_external)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    bg.add_task(_run, svc, sid)  # runs after the response is sent; poll GET /research/{id}
    return svc.store.get_session(sid)


@router.get("/research", response_model=list[SessionOut])
def list_sessions(svc: ResearchService = Depends(get_service)):
    return svc.store.list_sessions()


@router.get("/research/{sid}")
def detail(sid: int, svc: ResearchService = Depends(get_service)):
    b = svc.store.bundle(sid)
    if not b:
        raise HTTPException(404, "Session not found")
    return b


@router.get("/research/{sid}/report", response_class=HTMLResponse)
def report(sid: int, svc: ResearchService = Depends(get_service)):
    if not svc.store.get_session(sid):
        raise HTTPException(404, "Session not found")
    html = svc.store.get_report(sid)
    if not html:
        raise HTTPException(409, "Report not ready yet")
    return html


@router.get("/memory/stats")
def stats(svc: ResearchService = Depends(get_service)):
    return {"counts": svc.store.counts(), "strategies": svc.store.strategy_stats()}
