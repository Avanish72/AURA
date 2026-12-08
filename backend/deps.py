from functools import lru_cache

from fastapi import Header

from src.memory.store import MemoryStore
from src.service import ResearchService


@lru_cache(maxsize=256)
def _service(owner: str) -> ResearchService:
    return ResearchService(owner, MemoryStore(owner))


def get_service(x_user_id: str = Header(default="local", min_length=1, max_length=64, pattern="^[A-Za-z0-9_.-]+$")) -> ResearchService:
    """Owner identity comes from the X-User-Id header. Replace with real auth (JWT/OAuth) before exposing publicly."""
    return _service(x_user_id)
