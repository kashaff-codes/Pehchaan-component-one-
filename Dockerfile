# GPU training / API image. Used because Windows Application Control blocks unsigned
# PyTorch/scikit-learn DLLs on the dev laptop; Linux containers are unaffected.
#   docker build -t pehchaan-voice .
#   docker run --rm --gpus all -v "<repo>:/repo" -v "<data_root>:/data" -e PEHCHAAN_DATA=/data pehchaan-voice python scripts/run_all.py
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir numpy scipy pandas scikit-learn soundfile pyyaml tqdm matplotlib joblib \
    "transformers>=4.44,<5" huggingface_hub imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart mcp httpx pytest

ENV PYTHONUNBUFFERED=1 HF_HOME=/data/hf_cache
WORKDIR /repo
EXPOSE 8000
CMD ["uvicorn", "pehchaan.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
