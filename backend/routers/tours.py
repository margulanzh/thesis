"""Router: /api/tours — not yet implemented."""
from fastapi import APIRouter

router = APIRouter(prefix="/api/tours", tags=["Tours"])


@router.post("")
async def tours():
    return {"status": "not_implemented", "message": "Tours module is under development"}
