FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LLM_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct

WORKDIR /srv

COPY requirements.txt /srv/requirements.txt
RUN pip install --no-cache-dir -r /srv/requirements.txt

# GlitchTip/Sentry-SDK als eigener Layer: der requirements-Layer (torch etc.)
# bleibt damit gecacht und muss bei einem SDK-Update nicht neu gebaut werden.
# Version festgezurrt: so existieren Optionen wie send_default_pii (im
# sentiment-service fuehrt eine alte SDK-Version sonst zum Startcrash).
RUN pip install --no-cache-dir "sentry-sdk[fastapi]>=2.26,<3"
COPY app /srv/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host=0.0.0.0", "--port=8000"]
