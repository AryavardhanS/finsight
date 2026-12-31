FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY finsight ./finsight
COPY evaluation ./evaluation
RUN pip install --no-cache-dir '.[web,research]'
RUN useradd -m finsight && mkdir -p /data && chown finsight:finsight /data
ENV FINSIGHT_FACTS=/app/finsight/data/market_facts.csv FINSIGHT_RUN_DB=/data/runs.db FINSIGHT_REQUIRE_AUTH=1
USER finsight
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn","finsight.api:app","--host","0.0.0.0","--port","8000"]
