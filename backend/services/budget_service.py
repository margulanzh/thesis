"""
Budget Service — Level 2
Адаптация level2_budget.py под backend.
Вся логика вычислений сохранена, matplotlib убран.
Возвращает JSON-совместимый словарь.
"""

import io
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

SCENARIOS = ["pessimistic", "base", "optimistic"]


# ─── STEP 1: LOAD SALARY FUND FROM EMPLOYEES CSV ─────────────────────────────

def load_salary_fund(employees_bytes: bytes) -> float:
    """
    Читает employees.csv из байтов и вычисляет годовой фонд базовых окладов.

    Годовой фонд = sum(base_salary) × 12.
    Автоматически подставляется в params — пользователь не задаёт вручную.
    """
    df = pd.read_csv(io.BytesIO(employees_bytes), encoding="utf-8-sig")
    if "base_salary" not in df.columns:
        raise ValueError("employees CSV missing required column 'base_salary'")
    if df["base_salary"].isnull().any():
        raise ValueError("employees CSV: missing values in 'base_salary'")
    if (df["base_salary"] <= 0).any():
        raise ValueError("employees CSV: all base_salary values must be positive")
    return round(float(df["base_salary"].sum()) * 12, 0)


# ─── STEP 2: VALIDATE PARAMETERS ─────────────────────────────────────────────

def validate_params(params: dict) -> None:
    """
    Проверяет пользовательские параметры бюджета.

    Ожидаемая структура params:
        {
            "rent_annual":     float,
            "salaries_annual": float,   # подставляется автоматически
            "marketing_pct":   {"pessimistic": %, "base": %, "optimistic": %},
            "bonus_pct":       {"pessimistic": %, "base": %, "optimistic": %},
            "reserve_pct":     {"pessimistic": %, "base": %, "optimistic": %},
        }
    """
    required_top = {"rent_annual", "salaries_annual", "marketing_pct", "bonus_pct", "reserve_pct"}
    missing = required_top - set(params.keys())
    if missing:
        raise ValueError(f"Missing parameters: {missing}")

    for key in ("rent_annual", "salaries_annual"):
        if params[key] <= 0:
            raise ValueError(f"'{key}' must be positive, got {params[key]}")

    for pct_key in ("marketing_pct", "bonus_pct", "reserve_pct"):
        for sc in SCENARIOS:
            val = params[pct_key].get(sc)
            if val is None:
                raise ValueError(f"Missing '{pct_key}[{sc}]'")
            if not (0 <= val <= 100):
                raise ValueError(f"'{pct_key}[{sc}]' must be 0–100, got {val}")

    for sc in SCENARIOS:
        total_pct = (params["marketing_pct"][sc]
                     + params["bonus_pct"][sc]
                     + params["reserve_pct"][sc])
        if total_pct >= 100:
            raise ValueError(
                f"Scenario '{sc}': marketing_pct + bonus_pct + reserve_pct = "
                f"{total_pct:.1f}% ≥ 100% — no revenue left for fixed costs."
            )


# ─── STEP 3: MONTHLY P&L FOR ONE SCENARIO ────────────────────────────────────

def compute_monthly_pl(revenue: list, rent_annual: float,
                       salaries_annual: float, marketing_pct: float,
                       bonus_pct: float, reserve_pct: float) -> dict:
    """
    Считает ежемесячный P&L для одного сценария.

    Постоянные затраты равномерно распределяются на 12 месяцев.
    Переменные затраты (маркетинг, бонусы, резерв) масштабируются с выручкой.
    """
    rent_monthly     = rent_annual / 12
    salaries_monthly = salaries_annual / 12

    pl = {
        "revenue":           [],
        "rent":              [],
        "salaries":          [],
        "marketing":         [],
        "bonuses":           [],
        "reserve":           [],
        "total_fixed":       [],
        "total_variable":    [],
        "total_costs":       [],
        "operating_profit":  [],
        "cumulative_profit": [],
    }

    cumulative = 0.0

    for rev in revenue:
        mkt       = round(rev * marketing_pct / 100, 0)
        bonus     = round(rev * bonus_pct / 100, 0)
        res       = round(rev * reserve_pct / 100, 0)
        t_fixed   = round(rent_monthly + salaries_monthly, 0)
        t_var     = round(mkt + bonus + res, 0)
        t_costs   = round(t_fixed + t_var, 0)
        op_profit = round(rev - t_costs, 0)
        cumulative += op_profit

        pl["revenue"].append(round(rev, 0))
        pl["rent"].append(round(rent_monthly, 0))
        pl["salaries"].append(round(salaries_monthly, 0))
        pl["marketing"].append(mkt)
        pl["bonuses"].append(bonus)
        pl["reserve"].append(res)
        pl["total_fixed"].append(t_fixed)
        pl["total_variable"].append(t_var)
        pl["total_costs"].append(t_costs)
        pl["operating_profit"].append(op_profit)
        pl["cumulative_profit"].append(round(cumulative, 0))

    return pl


# ─── STEP 4: CVP ANALYSIS ────────────────────────────────────────────────────

def cvp_analysis(params: dict) -> dict:
    """
    Cost-Volume-Profit анализ: ежемесячный breakeven по каждому сценарию.

    CMR = 1 - (marketing_pct + bonus_pct + reserve_pct) / 100
    Breakeven Revenue = Monthly Fixed Costs / CMR
    """
    monthly_fixed = (params["rent_annual"] + params["salaries_annual"]) / 12
    breakeven = {}

    for sc in SCENARIOS:
        var_pct = (params["marketing_pct"][sc]
                   + params["bonus_pct"][sc]
                   + params["reserve_pct"][sc]) / 100
        cmr = 1.0 - var_pct
        breakeven[sc] = round(monthly_fixed / cmr, 0) if cmr > 0 else None

    return breakeven


# ─── STEP 5: EXTRACT LEVEL 3 BUDGETS ─────────────────────────────────────────

def extract_level3_budgets(pl_results: dict) -> dict:
    """Суммирует годовые бюджеты маркетинга, бонусов и резерва для Level 3."""
    out = {"marketing_budgets": {}, "bonus_budgets": {}, "reserve_budgets": {}}
    for sc in SCENARIOS:
        out["marketing_budgets"][sc] = round(sum(pl_results[sc]["marketing"]), 0)
        out["bonus_budgets"][sc]     = round(sum(pl_results[sc]["bonuses"]),   0)
        out["reserve_budgets"][sc]   = round(sum(pl_results[sc]["reserve"]),   0)
    return out


# ─── MAIN SERVICE FUNCTION ────────────────────────────────────────────────────

def run_budget(employees_bytes: bytes, level1_scenarios: dict, params: dict) -> dict:
    """
    Полный pipeline Level 2.

    Parameters:
        employees_bytes  -- байты CSV файла с сотрудниками
        level1_scenarios -- {
                              "pessimistic": list[float],   # 12 месячных выручек
                              "base":        list[float],
                              "optimistic":  list[float],
                              "forecast_months": list[str],
                            }
        params           -- {
                              "rent_annual":    float,
                              "marketing_pct":  {"pessimistic": %, "base": %, "optimistic": %},
                              "bonus_pct":      {"pessimistic": %, "base": %, "optimistic": %},
                              "reserve_pct":    {"pessimistic": %, "base": %, "optimistic": %},
                            }

    Returns:
        {
            "scenarios": {
                "pessimistic": { monthly P&L lists },
                "base":        { ... },
                "optimistic":  { ... },
            },
            "annual_summary": {
                "pessimistic": { revenue, total_costs, operating_profit, profit_margin,
                                 marketing, bonuses, reserve, rent, salaries },
                ...
            },
            "marketing_budgets": {"pessimistic": float, "base": float, "optimistic": float},
            "bonus_budgets":     { ... },
            "reserve_budgets":   { ... },
            "breakeven":         {"pessimistic": float, "base": float, "optimistic": float},
            "params":            { rent_annual, salaries_annual, marketing_pct,
                                   bonus_pct, reserve_pct },
            "forecast_months":   list[str],
        }
    """
    params = dict(params)
    params["salaries_annual"] = load_salary_fund(employees_bytes)

    validate_params(params)

    pl_results = {}
    for sc in SCENARIOS:
        pl_results[sc] = compute_monthly_pl(
            revenue         = level1_scenarios[sc],
            rent_annual     = params["rent_annual"],
            salaries_annual = params["salaries_annual"],
            marketing_pct   = params["marketing_pct"][sc],
            bonus_pct       = params["bonus_pct"][sc],
            reserve_pct     = params["reserve_pct"][sc],
        )

    breakeven  = cvp_analysis(params)
    l3_budgets = extract_level3_budgets(pl_results)

    annual_summary = {}
    for sc in SCENARIOS:
        pl  = pl_results[sc]
        rev = sum(pl["revenue"])
        profit = sum(pl["operating_profit"])
        annual_summary[sc] = {
            "revenue":          round(rev, 0),
            "total_costs":      round(sum(pl["total_costs"]), 0),
            "operating_profit": round(profit, 0),
            "profit_margin":    round(profit / rev * 100, 2) if rev > 0 else 0,
            "marketing":        round(sum(pl["marketing"]), 0),
            "bonuses":          round(sum(pl["bonuses"]), 0),
            "reserve":          round(sum(pl["reserve"]), 0),
            "rent":             round(sum(pl["rent"]), 0),
            "salaries":         round(sum(pl["salaries"]), 0),
        }

    return {
        "scenarios":         pl_results,
        "annual_summary":    annual_summary,
        "marketing_budgets": l3_budgets["marketing_budgets"],
        "bonus_budgets":     l3_budgets["bonus_budgets"],
        "reserve_budgets":   l3_budgets["reserve_budgets"],
        "breakeven":         breakeven,
        "params": {
            "rent_annual":     params["rent_annual"],
            "salaries_annual": params["salaries_annual"],
            "marketing_pct":   params["marketing_pct"],
            "bonus_pct":       params["bonus_pct"],
            "reserve_pct":     params["reserve_pct"],
        },
        "forecast_months": level1_scenarios["forecast_months"],
    }
