FROM python:3.12.8-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir --no-deps .

COPY configs configs
COPY tests tests

CMD ["sh", "-c", "python -m pytest && python -m mm bench --out results/benchmark.json"]
