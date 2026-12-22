# Build from the project root (Clg_Porject_Stocks/):   docker compose up --build
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 TZ_NAME=Asia/Kolkata
WORKDIR /app/production/backend
COPY production/backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY Dataset /app/Dataset
COPY production /app/production
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/health')"
# ONE worker on purpose: the 00:00 data sync and the in-memory cache live inside the process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
