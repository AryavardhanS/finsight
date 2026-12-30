FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY finsight ./finsight
COPY evaluation ./evaluation
RUN pip install --no-cache-dir '.[web,research]'
RUN useradd -m finsight
USER finsight
EXPOSE 8000
CMD ["uvicorn","finsight.api:app","--host","0.0.0.0","--port","8000"]
