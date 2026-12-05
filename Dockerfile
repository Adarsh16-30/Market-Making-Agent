FROM python:3.12.8-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src src
COPY tests tests

CMD ["sh", "-c", "python -m pytest -q && python -m src.run"]
