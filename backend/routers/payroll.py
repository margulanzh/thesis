"""
Router: /api/payroll
POST — Level 3C: GA-оптимизация распределения бонусного фонда по сотрудникам.

Принимает:
    - employees_file  (CSV)  — тот же файл, что и в /api/budget
    - kpi_file        (CSV)  — ежемесячные KPI сотрудников
    - pessimistic / base / optimistic (float) — бонусные бюджеты из /api/budget

Возвращает оптимальное распределение бонусов по каждому сотруднику и сценарию.
"""

import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from services.payroll_service import run_payroll

router = APIRouter(prefix="/api/payroll", tags=["Payroll Bonus GA"])


@router.post("")
async def payroll(
    # CSV файлы
    employees_file: UploadFile = File(...),
    kpi_file:       UploadFile = File(...),

    # Бонусные бюджеты из ответа /api/budget → поле bonus_budgets
    pessimistic: float = Form(...),
    base:        float = Form(...),
    optimistic:  float = Form(...),
):
    """
    Запускает Level 3C: Genetic Algorithm для распределения бонусного пула.

    Входные данные (multipart/form-data):
        employees_file  — CSV: employee_id, name, position, base_salary, bonus_weight
                          (тот же файл, что загружался в /api/budget)
        kpi_file        — CSV: employee_id, month_num, kpi_score
        pessimistic     — годовой бонусный бюджет, пессимистичный сценарий (тенге)
        base            — годовой бонусный бюджет, базовый сценарий (тенге)
        optimistic      — годовой бонусный бюджет, оптимистичный сценарий (тенге)

    Возвращает:
        scenarios:
            pessimistic / base / optimistic:
                employees        — детальная разбивка бонуса по каждому сотруднику
                total_bonus_paid — выплаченный бонусный фонд
                bonus_fund       — плановый бонусный фонд
                bonus_utilisation — использование фонда (%)
                total_payroll    — совокупный ФОТ (оклад + бонус)
                bonus_gap_ratio  — соотношение макс/мин бонуса (equity check)
                kpi_bonus_corr   — ранговая корреляция KPI↔бонус
                components       — компоненты целевой функции ГА
                history          — кривая сходимости ГА
        bonus_budgets     — бонусные бюджеты по сценариям
        annual_base_total — суммарный годовой базовый ФОТ
        employee_summary  — справочник сотрудников с KPI и merit-оценками
    """
    for upload, label in [(employees_file, "employees_file"), (kpi_file, "kpi_file")]:
        if not upload.filename.endswith(".csv"):
            raise HTTPException(status_code=400,
                                detail=f"{label}: only CSV files are accepted")

    employees_bytes = await employees_file.read()
    kpi_bytes       = await kpi_file.read()

    if len(employees_bytes) == 0:
        raise HTTPException(status_code=400, detail="employees_file is empty")
    if len(kpi_bytes) == 0:
        raise HTTPException(status_code=400, detail="kpi_file is empty")

    for val, name in [(pessimistic, "pessimistic"), (base, "base"), (optimistic, "optimistic")]:
        if val < 0:
            raise HTTPException(status_code=422,
                                detail=f"bonus budget '{name}' must be non-negative")

    bonus_budgets = {
        "pessimistic": pessimistic,
        "base":        base,
        "optimistic":  optimistic,
    }

    try:
        result = run_payroll(employees_bytes, kpi_bytes, bonus_budgets)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")

    return result
