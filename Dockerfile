# CPU-only image: runs the verified baseline + test suite.
# (GPU training needs the CUDA runtime and requirements-gpu.txt; use Colab/Kaggle or an nvidia/cuda image.)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY notebooks ./notebooks

RUN pip install --no-cache-dir -e . \
    && pytest -q \
    && python -m persian_ft.baseline --data data/sample_reviews.csv --out-dir results

CMD ["python", "-m", "persian_ft.baseline", "--data", "data/sample_reviews.csv", "--out-dir", "results"]
