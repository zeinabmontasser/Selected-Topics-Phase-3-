# Pneumonia classifier — serving image
FROM python:3.12-slim

WORKDIR /app

# libraries first, so this layer is cached when only the code or model changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# code, configuration, registry and the champion model only (not the data or results)
ARG MODEL_FILE=B_final.keras
COPY serve.py .
COPY mlops/config.json mlops/model_registry.json mlops/
COPY models/${MODEL_FILE} models/

# DICOM files are mounted at /data when the container runs
ENTRYPOINT ["python", "serve.py"]
CMD ["--help"]
