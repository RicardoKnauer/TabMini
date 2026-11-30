# Pinned base: Python 3.11.4, pip 23.1.2, Debian bullseye.
#
# No `apt-get`: the bullseye pool was removed from deb.debian.org and
# archive.debian.org is unreachable from the build hosts this project targets,
# so any apt step makes the build non-reproducible. The pinned requirements
# all resolve to wheels on this base (validated in a clean env — round-4
# integration), so no system packages are needed.
#
# No conda env clone: the round-3 image hardlinked the base env
# (`cp -al /opt/conda ...`) because conda channels were unreachable; that
# produced a fragile two-env layout. Here the requirements install directly
# into the base env.
FROM continuumio/miniconda3:23.5.2-0

ARG METHOD

COPY requirements/requirements_${METHOD}.txt /tmp/requirements.txt
# `python -m pip` (not bare `pip`): guarantees the base env's interpreter and
# its site-packages are the install target.
RUN /opt/conda/bin/python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    conda clean -afy

ENV APP_HOME=/app
WORKDIR $APP_HOME
COPY . $APP_HOME
# execute_tabmini.sh runs the container as the caller's uid:gid. example.py
# creates ./workdir next to itself (in /app, which the COPY above leaves
# root-owned), so /app must be writable by an arbitrary uid. The container is
# ephemeral, so loosening these permissions is safe.
RUN chmod -R a+rwX /app

# Run the base env's python directly: it carries all the dependencies.
ENTRYPOINT ["/opt/conda/bin/python", "example.py"]
