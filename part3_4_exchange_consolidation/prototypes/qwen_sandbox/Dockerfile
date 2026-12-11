FROM python:3.12-slim-bookworm
RUN python -m pip install --no-cache-dir pandas==2.2.3 numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1
COPY workspace.py /opt/conpath/workspace.py
RUN mkdir -p /work /data && chmod 0555 /opt/conpath/workspace.py
USER 65534:65534
WORKDIR /work
