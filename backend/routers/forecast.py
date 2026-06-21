"""
Router: /api/forecast
POST — принимает CSV файл, возвращает результаты Level 1 (прогноз выручки)
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from services.forecast_service import run_forecast
from state import level1_csv_cache

router = APIRouter(prefix="/api/forecast", tags=["Forecast"])


@router.post("")
async def forecast(file: UploadFile = File(...)):
    """
    Принимает CSV файл с историческими данными турагентства.
    Запускает Level 1 pipeline: регрессия + Monte Carlo.

    Ожидаемые колонки CSV:
        t, month_num, year, period, revenue (обязательные)
        + season, tourists_count, avg_check, marketing_spend, operational_cost (опциональные)

    Возвращает:
        - Качество модели (MAPE)
        - Прогноз по 3 сценариям на 12 месяцев
        - Исторические данные + fitted линия регрессии
        - Monte Carlo bands (P10/P25/P75/P90)
        - Распределение первого прогнозного месяца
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

    # Кешируем Level 1 CSV для повторного использования в /api/reserve (сезонный риск)
    level1_csv_cache["bytes"] = file_bytes

    try:
        result = run_forecast(file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

    return result
