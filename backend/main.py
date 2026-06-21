"""
Budget Planning API — точка входа FastAPI приложения
Диссертация: "Development of models and methods for planning
              and optimizing the enterprise budget"
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import forecast, budget, tours, marketing, payroll, opex, reserve

app = FastAPI(
    title="Budget Planning API",
    description="API для планирования и оптимизации бюджета турагентства",
    version="1.0.0",
)

# CORS — разрешаем запросы с фронтенда Next.js
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Подключение роутеров
app.include_router(forecast.router)
app.include_router(budget.router)
app.include_router(tours.router)
app.include_router(marketing.router)
app.include_router(payroll.router)
app.include_router(opex.router)
app.include_router(reserve.router)


@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "Budget Planning API is running",
        "docs": "/docs",
    }
