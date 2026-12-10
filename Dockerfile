FROM apache/airflow:2.10.5-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/aps-venv /store/mlflow /store/router \
    && chown -R airflow:root /opt/aps-venv /store

USER airflow
COPY requirements.txt /tmp/aps-requirements.txt
RUN python -m venv /opt/aps-venv \
    && /opt/aps-venv/bin/pip install --no-cache-dir -r /tmp/aps-requirements.txt

USER root
RUN mkdir -p /opt/airflow/state && chown airflow:root /opt/airflow/state
USER airflow

WORKDIR /workspace
COPY requirements.txt /workspace/requirements.txt
ENV PYTHONPATH=/workspace OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY app.py /workspace/
COPY maintenance /workspace/maintenance
COPY dags /opt/airflow/dags
