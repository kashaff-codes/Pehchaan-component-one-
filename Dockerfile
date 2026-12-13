# GPU training / API image. Used because Windows Application Control blocks unsigned
# PyTorch/scikit-learn DLLs on the dev laptop; Linux containers are unaffected.
#   docker build -t pehchaan-voice .
#   docker run --rm --gpus all -v "<repo>:/repo" -v "<data_root>:/data" -e PEHCHAAN_DATA=/data pehchaan-voice python scripts/run_all.py
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# transformers pinned to 4.49: facebook/wav2vec2-xls-r-300m ships only pytorch_model.bin, and
# transformers >= 4.50 refuses to torch.load .bin weights with torch < 2.6.

RUN pip install --no-cache-dir numpy scipy pandas scikit-learn soundfile pyyaml tqdm matplotlib joblib \
    "transformers==4.49.0" huggingface_hub imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart mcp httpx pytest

ENV PYTHONUNBUFFERED=1 HF_HOME=/data/hf_cache
WORKDIR /repo
EXPOSE 8000
CMD ["uvicorn", "pehchaan.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
