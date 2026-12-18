# Socia's own image with a Python kernel for VS Code: the notebooks run her code with her exact libraries.
# start.sh passes the image the running Socia uses.
ARG BASE=ghcr.io/pranjallk1995/luna-socia-ui:v2.1.1
FROM ${BASE}
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system ipykernel "nvidia-ml-py>=12" matplotlib
# Training (notebook 03): torch, PEFT and bitsandbytes in their own environment, which also sees Socia's
# libraries, so hers stay exactly as they are. Its kernel is "Luna training (torch)". cu128 for the RTX 50s.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/local/bin/python --system-site-packages /opt/train \
 && uv pip install --python /opt/train/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 \
 && uv pip install --python /opt/train/bin/python transformers==4.56.2 peft==0.17.1 bitsandbytes==0.47.0 \
      accelerate==1.10.1 sentencepiece==0.2.1 ipykernel \
 && /opt/train/bin/python -m ipykernel install --prefix /usr/local --name luna-train --display-name "Luna training (torch)"
# Pictures (notebook 02): Luna Sentia's image model run step by step, with imagegen's exact libraries
# (Luna_Sentia/imagegen: its Dockerfile and requirements.txt; keep these pins the same). Its own environment,
# which sees Socia's libraries too; its kernel is "Luna pictures (diffusers)". The weights are imagegen's
# volume, mounted read-only at /imagegen (.devcontainer/devcontainer.json). The kernel puts its own CUDA 13 libraries
# on LD_LIBRARY_PATH: Socia's image points it at her CUDA 12 cuDNN, whose parts PyTorch would otherwise mix with
# its own (CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/local/bin/python --system-site-packages /opt/pictures \
 && uv pip install --python /opt/pictures/bin/python --index-url https://download.pytorch.org/whl/cu130 \
      torch==2.14.1 torchvision==0.29.1 \
 && uv pip install --python /opt/pictures/bin/python \
      "diffusers @ https://github.com/huggingface/diffusers/archive/e24786a5d347439a2847be74c4a61405426fbb42.zip" \
      transformers==5.23.0 accelerate==1.16.0 bitsandbytes==0.50.2 torchao==0.18.0 huggingface_hub==2.4.0 \
      safetensors==0.8.0 pillow==13.0.0 ipykernel \
 && /opt/pictures/bin/python -m ipykernel install --prefix /usr/local --name luna-pictures \
      --display-name "Luna pictures (diffusers)" \
 && /opt/pictures/bin/python -c 'import json, pathlib; \
spec = pathlib.Path("/usr/local/share/jupyter/kernels/luna-pictures/kernel.json"); kernel = json.loads(spec.read_text()); \
nvidia = "/opt/pictures/lib/python3.12/site-packages/nvidia"; \
kernel["env"] = {"LD_LIBRARY_PATH": f"{nvidia}/cudnn/lib:{nvidia}/cu13/lib"}; spec.write_text(json.dumps(kernel, indent=1))'
ENV IMAGEGEN_DATA=/imagegen IMAGEGEN_CODE=/sentia-imagegen
# You, inside: files the notebooks write (results/) are yours on this machine.
ARG UID=1000
ARG GID=1000
RUN groupadd -g "$GID" luna && useradd -m -u "$UID" -g "$GID" -s /bin/bash luna \
 && mkdir -p /training && chown luna:luna /training
USER luna
# The base model, adapters and llama.cpp's converters, in the luna_socia_training volume (about 17 GB).
ENV HF_HOME=/training/hf
ENV PYTHONPATH=/workspace/ui:/workspace/notebooks
WORKDIR /workspace/notebooks
CMD ["sleep", "infinity"]
