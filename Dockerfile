# pinned by digest as well as tag, so a rebuilt tag can't change the base under us
FROM python:3.12.8-slim@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml .
COPY src src
RUN pip install --no-deps .

COPY configs configs
COPY tests tests

RUN useradd --create-home app && chown -R app /app
USER app

CMD ["sh", "-c", "python -m pytest -p no:cacheprovider && python -m mm bench --out results/benchmark.json"]
