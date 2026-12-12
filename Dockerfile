# CPU image for the sealed run. Build with network, run without it:
#   docker build -t muscledecode .
#   scripts/run_sealed.sh /path/to/slice.dcm 13
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/nonexistent \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    DO_NOT_TRACK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml .
COPY muscledecode ./muscledecode
COPY models ./models
ENV MUSCLEDECODE_MODELS=/app/models/musclemap
RUN pip install --no-deps . \
 && python -c "import matplotlib.font_manager"  # build font cache now, not at run time

USER nobody
ENTRYPOINT ["python", "-m", "muscledecode.cli"]
