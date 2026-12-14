# One image for both the API and the Telegram bot; docker-compose.yml chooses the command.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1

WORKDIR /code

# Dependencies first: Docker caches this layer, so a code change doesn't reinstall everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data

# Run as a normal user, not root. /code/db holds the SQLite database (a volume in docker-compose.yml).
RUN useradd --create-home appuser && mkdir /code/db && chown appuser /code/db
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]