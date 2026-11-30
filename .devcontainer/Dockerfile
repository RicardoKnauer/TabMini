# Same pinned base and constraints as the main Dockerfile (see its header
# comments): no apt (bullseye pool dead), no conda env clone (requirements
# install into the base env, Python 3.11.4).
FROM continuumio/miniconda3:23.5.2-0

COPY requirements/requirements.txt /tmp/requirements.txt
RUN /opt/conda/bin/python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    conda clean -afy
