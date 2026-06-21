"""Router: /api/opex — not yet implemented."""
from fastapi import APIRouter

router = APIRouter(prefix="/api/opex", tags=["OpEx"])


@router.post("")
async def opex():
    return {"status": "not_implemented", "message": "OpEx module is under development"}
