"""
Router: /api/reserve
POST — принимает CSV отмен + данные Level 2, возвращает результаты Level 3 по резервам.

Level 1 CSV (для сезонного риска) берётся из кеша, сохранённого при вызове /api/forecast.
Если кеш пуст — можно передать level1_file явно.
"""

import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from services.reserve_service import run_reserve
from state import level1_csv_cache

router = APIRouter(prefix="/api/reserve", tags=["Reserve Allocation"])


@router.post("")
async def reserve_allocation(
    # CSV с историческими данными об отменах туров
    cancellations_file: UploadFile = File(...),

    # CSV Level 1 — опционально; если не передан, берётся из кеша /api/forecast
    level1_file: UploadFile = File(None),

    # Ежемесячные выручки из Level 2 (JSON-массивы из 12 значений)
    pessimistic:     str = Form(...),
    base:            str = Form(...),
    optimistic:      str = Form(...),
    forecast_months: str = Form(...),

    # Параметры из Level 2
    rent_annual:     float = Form(...),
    salaries_annual: float = Form(...),

    # Процент резерва по каждому сценарию (из Level 2)
    reserve_pct_pessimistic: float = Form(...),
    reserve_pct_base:        float = Form(...),
    reserve_pct_optimistic:  float = Form(...),
):
    """
    Запускает Level 3 pipeline: резервный бюджет по категориям риска.

    Входные данные (multipart/form-data):
        cancellations_file      — CSV (year, month_num, total_bookings,
                                   total_cancellations, cancellation_losses)
        level1_file             — CSV Level 1 (опционально; иначе из кеша /api/forecast)
        pessimistic / base /
        optimistic              — JSON-массивы ежемесячной выручки из Level 2
        forecast_months         — JSON-массив меток месяцев из Level 1
        rent_annual             — годовая аренда (тенге)
        salaries_annual         — годовой ФОТ (тенге) из params Level 2
        reserve_pct_*           — % резерва по сценариям из Level 2

    Возвращает:
        - Распределение резерва по 4 категориям риска (по 3 сценариям)
        - CVaR₉₀ по каждому риску
        - Веса распределения
        - Сводки Monte Carlo симуляций (гистограммы + квантили)
        - Оценённые параметры рисков
    """
    if not cancellations_file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="cancellations_file must be a CSV")

    cancellations_bytes = await cancellations_file.read()
    if len(cancellations_bytes) == 0:
        raise HTTPException(status_code=400, detail="cancellations_file is empty")

    # Level 1 CSV: явно переданный файл или кеш из /api/forecast
    if level1_file is not None:
        if not level1_file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="level1_file must be a CSV")
        level1_bytes = await level1_file.read()
        if len(level1_bytes) == 0:
            raise HTTPException(status_code=400, detail="level1_file is empty")
    else:
        level1_bytes = level1_csv_cache.get("bytes")
        if level1_bytes is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Level 1 data not found in cache. "
                    "Either call /api/forecast first, or pass level1_file explicitly."
                ),
            )

    # Парсинг JSON-строк
    try:
        pessimistic_list     = json.loads(pessimistic)
        base_list            = json.loads(base)
        optimistic_list      = json.loads(optimistic)
        forecast_months_list = json.loads(forecast_months)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in scenario fields: {e}")

    # Валидация массивов выручки
    for name, values in [("pessimistic", pessimistic_list),
                          ("base", base_list),
                          ("optimistic", optimistic_list)]:
        if not isinstance(values, list) or len(values) != 12:
            raise HTTPException(
                status_code=422,
                detail=f"Scenario '{name}' must be a JSON array of exactly 12 values",
            )
        if any(v < 0 for v in values):
            raise HTTPException(
                status_code=422,
                detail=f"Scenario '{name}' contains negative values",
            )

    # Валидация числовых параметров
    for name, val in [("rent_annual", rent_annual), ("salaries_annual", salaries_annual)]:
        if val <= 0:
            raise HTTPException(
                status_code=422,
                detail=f"'{name}' must be positive, got {val}",
            )

    for name, val in [
        ("reserve_pct_pessimistic", reserve_pct_pessimistic),
        ("reserve_pct_base",        reserve_pct_base),
        ("reserve_pct_optimistic",  reserve_pct_optimistic),
    ]:
        if not (0 < val <= 100):
            raise HTTPException(
                status_code=422,
                detail=f"'{name}' must be between 0 and 100, got {val}",
            )

    level2_scenarios = {
        "pessimistic": pessimistic_list,
        "base":        base_list,
        "optimistic":  optimistic_list,
    }
    reserve_pct = {
        "pessimistic": reserve_pct_pessimistic,
        "base":        reserve_pct_base,
        "optimistic":  reserve_pct_optimistic,
    }

    try:
        result = run_reserve(
            cancellations_bytes = cancellations_bytes,
            level1_bytes        = level1_bytes,
            level2_scenarios    = level2_scenarios,
            reserve_pct         = reserve_pct,
            rent_annual         = rent_annual,
            salaries_annual     = salaries_annual,
            forecast_months     = forecast_months_list,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

    return result
