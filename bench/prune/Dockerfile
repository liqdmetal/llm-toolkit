# EvalPlus scorer. Datasets and ground truth are baked in, so it runs with --network none.
FROM python:3.12-slim
RUN pip install --no-cache-dir evalplus==0.3.1
ENV HOME=/opt/h PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /opt/h /out
COPY score.py /opt/score.py
# Runs only the datasets' own reference solutions; fails the build if they do not pass.
RUN python /opt/score.py gold /tmp/gold && rm -rf /tmp/gold && chmod -R a+rX /opt
ENTRYPOINT ["python", "/opt/score.py"]
