# FCD Lesion Finder with FreeSurfer 7.4.1, FastSurfer 2.5.4 and nnU-Net v2.
# The models and the FreeSurfer licence are mounted at run time, not built in.
#
#   docker build -f docker/Dockerfile -t fcd-lesion-finder .
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    GRADIO_ANALYTICS_ENABLED=False \
    FREESURFER_HOME=/opt/freesurfer FASTSURFER_HOME=/opt/FastSurfer \
    FCDF_FASTSURFER_PYTHON=/opt/fastsurfer-venv/bin/python \
    FS_LICENSE=/license/license.txt FCDF_MODELS=/models FCDF_JOBS=/data/jobs \
    UV_PYTHON_INSTALL_DIR=/opt/python PATH=/opt/venv/bin:/root/.local/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        tcsh bc curl git ca-certificates libgomp1 dcm2niix perl file \
        libglu1-mesa libxmu6 libxt6 libjpeg62 libquadmath0 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/freesurfer-linux-ubuntu22_amd64-7.4.1.tar.gz \
    | tar -xz -C /opt \
        --exclude='freesurfer/trctrain' --exclude='freesurfer/subjects/bert' --exclude='freesurfer/subjects/cvs_avg35*' \
        --exclude='freesurfer/subjects/fsaverage[3456]' --exclude='freesurfer/subjects/V1_average' \
        --exclude='freesurfer/average/mult-comp-cor' --exclude='freesurfer/average/samseg' --exclude='freesurfer/models' \
    && ln -s subjects /opt/freesurfer/subjets

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && git -c advice.detachedHead=false clone -q --depth 1 --branch v2.5.4 https://github.com/Deep-MI/FastSurfer.git /opt/FastSurfer \
    && uv venv -q --python 3.12 /opt/fastsurfer-venv \
    && cd /opt/FastSurfer && uv pip install -q --python /opt/fastsurfer-venv/bin/python -r requirements.txt --torch-backend cu126 \
    && PYTHONPATH=/opt/FastSurfer /opt/fastsurfer-venv/bin/python FastSurferCNN/download_checkpoints.py --all

COPY . /src/fcd-lesion-finder
RUN uv venv -q --python 3.12 /opt/venv \
    && uv pip install -q --python /opt/venv/bin/python --torch-backend cu126 "torch!=2.9.*" "/src/fcd-lesion-finder[dev]" \
    && cd /src/fcd-lesion-finder && /opt/venv/bin/python -m pytest -q

RUN mkdir -p /models /license /data/jobs
VOLUME ["/data"]
EXPOSE 7860
ENTRYPOINT ["fcdfinder"]
CMD ["app", "--host", "0.0.0.0", "--port", "7860"]
