"""
Router: /api/marketing
POST — принимает CSV файл + бюджеты из Level 2, возвращает результаты Level 3B (PSO по каналам)
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from services.marketing_service import run_marketing_allocation

router = APIRouter(prefix="/api/marketing", tags=["Marketing Allocation"])


@router.post("")
async def marketing_allocation(
    file:        UploadFile = File(...),
    pessimistic: float      = Form(...),
    base:        float      = Form(...),
    optimistic:  float      = Form(...),
):
    """
    Принимает CSV файл с историческими данными маркетинговых каналов
    и бюджеты маркетинга по 3 сценариям из Level 2.

    Запускает Level 3B pipeline: PSO оптимизация по 6 маркетинговым каналам.

    Input (multipart/form-data):
        file        — CSV файл (marketing_data.csv)
        pessimistic — маркетинговый бюджет, пессимистичный сценарий (float)
        base        — маркетинговый бюджет, базовый сценарий (float)
        optimistic  — маркетинговый бюджет, оптимистичный сценарий (float)

    Ожидаемые колонки CSV:
        channel, spend, attributed_revenue, month_num, year (обязательные)

    Возвращает:
        - Распределение бюджета по 6 каналам (Instagram, TikTok, Google, YouTube,
          Outdoor, Партнёрские программы)
        - ROI по каждому каналу с учётом насыщения
        - Структуру распределения (%)
        - Адаптивные границы PSO (min_share/max_share), выведенные из данных по каналам
        - Анализ активных ограничений PSO (constraint_status) по каждому каналу
        - Калиброванные параметры (base_roi, saturation, synergy_matrix, adaptive_bounds)
        - Сценарные поправочные коэффициенты ROI
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are accepted"
        )

    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    marketing_budgets = {
        "pessimistic": pessimistic,
        "base":        base,
        "optimistic":  optimistic,
    }

    for key, value in marketing_budgets.items():
        if value <= 0:
            raise HTTPException(
                status_code=422,
                detail=f"Marketing budget for '{key}' must be positive, got {value}"
            )

    try:
        result = run_marketing_allocation(file_bytes, marketing_budgets)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

    return result
