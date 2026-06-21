"""
Router: /api/budget
POST — принимает CSV сотрудников + параметры от пользователя + сценарии Level 1.
Возвращает результаты Level 2: monthly P&L, CVP breakeven, бюджеты для Level 3.
"""

import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from services.budget_service import run_budget

router = APIRouter(prefix="/api/budget", tags=["Budget P&L"])


@router.post("")
async def budget(
    # CSV с сотрудниками — для автоматического расчёта зарплатного фонда
    employees_file: UploadFile = File(...),

    # Сценарии Level 1 — 12 месячных значений выручки (JSON-строки)
    pessimistic:     str = Form(...),
    base:            str = Form(...),
    optimistic:      str = Form(...),
    forecast_months: str = Form(...),

    # Аренда офиса (тенге/год) — вводится пользователем
    rent_annual: float = Form(...),

    # Маркетинговый бюджет — % от месячной выручки, по сценариям
    marketing_pct_pessimistic: float = Form(...),
    marketing_pct_base:        float = Form(...),
    marketing_pct_optimistic:  float = Form(...),

    # Бонусы сотрудникам — % от месячной выручки, по сценариям
    bonus_pct_pessimistic: float = Form(...),
    bonus_pct_base:        float = Form(...),
    bonus_pct_optimistic:  float = Form(...),

    # Резервный фонд — % от месячной выручки, по сценариям
    reserve_pct_pessimistic: float = Form(...),
    reserve_pct_base:        float = Form(...),
    reserve_pct_optimistic:  float = Form(...),
):
    """
    Принимает результаты Level 1 + пользовательские параметры.
    Запускает Level 2 pipeline: monthly P&L + CVP breakeven.

    Входные данные (multipart/form-data):
        employees_file              -- CSV с колонками: employee_id, name, position,
                                       base_salary, bonus_weight
        pessimistic / base /
        optimistic / forecast_months -- JSON-строки из ответа /api/forecast
        rent_annual                 -- годовая аренда (тенге)
        marketing_pct_*             -- % выручки → маркетинг (по сценариям)
        bonus_pct_*                 -- % выручки → бонусы (по сценариям)
        reserve_pct_*               -- % выручки → резервный фонд (по сценариям)

    Возвращает:
        - Monthly P&L по трём сценариям (выручка, все статьи затрат, прибыль)
        - Годовые итоги (выручка, прибыль, маржа)
        - Breakeven (CVP) по каждому сценарию
        - Бюджеты маркетинга / бонусов / резерва для Level 3
        - Пересчитанный зарплатный фонд из employees.csv
    """
    if not employees_file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted for employees")

    employees_bytes = await employees_file.read()
    if len(employees_bytes) == 0:
        raise HTTPException(status_code=400, detail="employees file is empty")

    # Парсим JSON-строки в списки
    try:
        pessimistic_list     = json.loads(pessimistic)
        base_list            = json.loads(base)
        optimistic_list      = json.loads(optimistic)
        forecast_months_list = json.loads(forecast_months)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in scenario fields: {e}")

    # Валидация длины списков
    for name, values in [("pessimistic", pessimistic_list),
                          ("base", base_list),
                          ("optimistic", optimistic_list)]:
        if not isinstance(values, list) or len(values) != 12:
            raise HTTPException(
                status_code=422,
                detail=f"Scenario '{name}' must be a JSON array of exactly 12 values"
            )
        if any(v < 0 for v in values):
            raise HTTPException(
                status_code=422,
                detail=f"Scenario '{name}' contains negative values"
            )

    level1_scenarios = {
        "pessimistic":    pessimistic_list,
        "base":           base_list,
        "optimistic":     optimistic_list,
        "forecast_months": forecast_months_list,
    }

    params = {
        "rent_annual": rent_annual,
        "marketing_pct": {
            "pessimistic": marketing_pct_pessimistic,
            "base":        marketing_pct_base,
            "optimistic":  marketing_pct_optimistic,
        },
        "bonus_pct": {
            "pessimistic": bonus_pct_pessimistic,
            "base":        bonus_pct_base,
            "optimistic":  bonus_pct_optimistic,
        },
        "reserve_pct": {
            "pessimistic": reserve_pct_pessimistic,
            "base":        reserve_pct_base,
            "optimistic":  reserve_pct_optimistic,
        },
    }

    try:
        result = run_budget(employees_bytes, level1_scenarios, params)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

    return result
