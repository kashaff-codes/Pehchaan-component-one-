# Hugging Face Space (Docker SDK, free CPU). Self-contained: code, config and the deployed
# pehchaan-voice-0.3 weights are copied in; nothing is mounted. Built by scripts/deploy_space.py.
FROM python:3.11-slim

RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir numpy scipy pandas scikit-learn soundfile pyyaml tqdm joblib \
        "transformers==4.49.0" huggingface_hub imageio-ffmpeg fastapi "uvicorn[standard]" python-multipart

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1 \
    PEHCHAAN_SSL_FROM_CONFIG=1 PEHCHAAN_DATA=/tmp/pehchaan-data
WORKDIR /home/user/app

# config.json of the XLS-R architecture only (a few KB); the weights come from model.pt
RUN python -c "from transformers import Wav2Vec2Config; Wav2Vec2Config.from_pretrained('facebook/wav2vec2-xls-r-300m')"

COPY --chown=user . .
# load the model at build time once, so a broken image fails the build instead of the first request
RUN python -c "from pehchaan.voice.infer import get_detector; d = get_detector(); print('loaded', d.version, d.name)"

EXPOSE 7860
CMD ["uvicorn", "pehchaan.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
