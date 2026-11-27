# Public demo image: chat over a prebuilt library, with ingestion turned off (RAG_DEMO_MODE).
# Build context needs demo/rag_demo.sqlite3, which is not committed (see demo/README.md).
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .
RUN mkdir -p /app/data && chown user /app/data
COPY --chown=user demo/rag_demo.sqlite3 /app/data/rag_app.sqlite3

USER user
ENV HOST=0.0.0.0 \
    PORT=7860 \
    RAG_DEMO_MODE=1 \
    RAG_APP_DATABASE=/app/data/rag_app.sqlite3
EXPOSE 7860
# OPENROUTER_API_KEY comes from the platform's secrets, never from the image.
CMD ["video-rag"]
