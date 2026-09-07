# c4-VM live demo Space (Gradio, GPU-capable).  The light models (minimal pure-forward
# + d64 CleverVM) run byte-exact; the heavy d3200 builds are REFERENCED (never loaded).
FROM python:3.12-slim

ENV PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf \
    PORT=7860

WORKDIR /app

# system deps kept minimal (CPU wheels of torch pull their own CUDA libs on a GPU Space)
RUN apt-get update && apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Vendor the app + the shared runtime + the light model repos + the c4_min package.
# push_space.sh stages these next to app.py before upload:
#   space/app.py
#   space/c4vm_runtime/           (copied from hf_release/c4vm_runtime)
#   space/models/c4-vm-minimal/           (config + model.safetensors + modeling)
#   space/models/c4-vm-minparam-runtime/  (clever_vm_runtime + c4vm_opgather)
#   space/c4_min/                 (the clean-room c4 VM package, for byte-exact demos)
COPY . /app

# make the vendored c4_min + model repos importable
ENV PYTHONPATH=/app:/app/c4_min:/app/models/c4-vm-minimal:/app/models/c4-vm-minparam-runtime

EXPOSE 7860
CMD ["python", "app.py"]
