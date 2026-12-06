FROM quay.io/jupyter/scipy-notebook@sha256:335e171343034e5fcd477e03dde03aad5a56d3b1c84f49d457332a605bce29c9
USER root
WORKDIR /workspace
COPY workspace/ /workspace/
RUN mkdir -p /workspace/submission && chmod 1777 /workspace/submission
USER jovyan
