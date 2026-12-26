# Pehchaan: voice module (`pehchaan-voice-0.3`)

Screens speech for signs of cloning or synthesis, as a defence against voice-impersonation
social engineering (vishing). Built for the Information Security CCP (CSC-407) as a real
Pehchaan component: the face module (Neural Networks CCP) joins this repository later and
shares only the output contract in `pehchaan/common/contract.py`.

**A result is a screening result, not proof.** A high score holds the transaction until the caller
is verified another way, an inconclusive score goes to a person, and a low score never proves the
voice is real.

## v0.3: modern TTS engines

v0.2 missed some current voices (a Google Translate clip scored 0.007). v0.3 adds speech from five current
engines (Microsoft neural voices, Piper, Meta MMS-TTS, Google TTS, Kokoro-82M; English, Urdu, Hindi) and
continues training from v0.2. Google TTS and Kokoro are never trained on. Whole files, scored like the API:

| Test set | v0.2 flagged | v0.3 flagged |
|---|---|---|
| Unseen engine: Kokoro-82M (300 files) | 7.7% | 82.7% |
| Unseen engine: Google TTS (270) | 59.3% | 100% |
| Trained engines, unseen voices and texts (902) | 73.6% | 99.9% |
| Real English speech, false alarms (400) | 1.5% | 4.2% |
| Real Urdu speech, false alarms (400) | 21.0% | 16.2% |

The cost: ASVspoof 5 eval EER 4.3% -> 4.8% and Urdu EER 2.6% -> 4.1% (clip level). Commercial cloning
services (e.g. ElevenLabs) are untested. Rebuild the set with `scripts/make_modern_tts.py`, cache it with
`scripts/add_modern_tts.py`, retrain with `run_all.py --only train_xlsr`, and compare versions with
`scripts/eval_files.py --versions pehchaan-voice-0.2 pehchaan-voice-0.3`.

## Layout

```
configs/voice.yaml           every tunable value (subset sizes, window, learning rates, bands)
pehchaan/common/contract.py  shared output contract: bands, fixed wording, SHA-256, JSON fields
pehchaan/voice/audio.py      shared preprocessing (training, evaluation and API use the same code)
pehchaan/voice/data.py       protocols -> data manifest -> cached 4 s clips
pehchaan/voice/augment.py    training-only augmentation (codecs, 8 kHz, noise, reverb, gain, speed)
pehchaan/voice/models/       LFCC + Random Forest, AASIST, XLS-R + AASIST
pehchaan/voice/train.py      training, experiment log, score files
pehchaan/voice/evaluate.py   all tests, calibration on dev, figures, model selection
pehchaan/voice/report.py     report draft built from results files only
pehchaan/voice/infer.py      deployed detector (sliding 4 s windows, 2 s hop)
pehchaan/api/app.py          FastAPI: /health, /v1/voice/model-info, /v1/voice/check
pehchaan/mcp_server.py       MCP tool check_audio
scripts/run_all.py           resumable pipeline
scripts/fetch_*.py           dataset downloaders
results/                     manifest, experiment log, metrics, tables, figures, REPORT_DRAFT.md
```

## Setup

```powershell
py -3.12 -m venv C:\Users\<you>\.venvs\pehchaan
C:\Users\<you>\.venvs\pehchaan\Scripts\Activate.ps1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Data (never committed)

Datasets live outside the repo, under `paths.data_root` in `configs/voice.yaml` (or the env var `PEHCHAAN_DATA`).
Keep this folder out of OneDrive and other synced folders.

| Dataset | Licence | How to get it |
|---|---|---|
| ASVspoof 5 (Zenodo 10.5281/zenodo.14498691) | ODC-By 1.0 (commercial use with attribution; speakers' personality/privacy rights not covered) | `python scripts/fetch_asvspoof5.py --dest <data_root>/raw/asvspoof5 --files flac_T_aa.tar flac_D_aa.tar flac_E_aa.tar flac_E_ab.tar`, plus `ASVspoof5_protocols.tar.gz` unpacked in the same folder |
| LUMS Urdu deepfake audio (Munir et al., ACL Findings 2024) | **CC BY-NC 4.0, non-commercial only** | `python scripts/fetch_urdu.py --dest <data_root>/raw/lums_urdu --per 80` |

The ASVspoof tars can be used while still downloading: `run_all.py` extracts every complete file
from the downloaded prefix and samples from the protocol files. Official speaker-disjoint
partitions are kept; nothing is re-split.

## Run

```powershell
python scripts/run_all.py                  # extract -> manifest -> augment -> train x3 -> evaluate -> report
python scripts/run_all.py --from evaluate  # redo from a step
pytest -q
uvicorn pehchaan.api.app:app --port 8000   # web page at http://localhost:8000/ , Swagger UI at /docs
python -m pehchaan.mcp_server              # MCP (stdio): check_audio
```

### Deploy (Hugging Face Space)

`deploy/hf_space/` holds a self-contained CPU image: code, config and only the deployed model's
weights are copied in, and XLS-R is built from its config (`PEHCHAAN_SSL_FROM_CONFIG=1`) because
`model.pt` already holds every weight. The build loads the model once, so a broken image fails to build. It needs about 2.3 GB of RAM.
Hugging Face now requires a PRO account for Docker Spaces; the same image runs on any Docker host.

To share it from this PC for free, `scripts\host_tunnel.ps1 start` runs the image plus a Cloudflare
quick tunnel and prints a public `https://….trycloudflare.com` link (`url` reprints it, `stop` ends it).
The link lives only while the PC and Docker run, and changes on every start.

```powershell
hf auth login
python scripts/deploy_space.py --stage <empty folder>                         # build context only
docker build -t pehchaan-space <folder>; docker run -p 7860:7860 pehchaan-space  # test locally
python scripts/deploy_space.py --stage <empty folder> --push <user>/<space>   # create or update the Space
```

## Output contract

```json
{
  "modality": "audio",
  "score": 0.91,
  "label": "signs_consistent_with_ai_generation",
  "statement": "Signs consistent with AI generation were detected. This is a screening result, not proof.",
  "duration_s": 42.0,
  "segments": [{"start_s": 12.0, "end_s": 16.0, "score": 0.91}],
  "sha256": "<hash of the uploaded file>",
  "model_version": "pehchaan-voice-0.3",
  "timestamp": "<ISO time with +05:00>"
}
```

`score` is the calibrated probability that the speech is synthetic (Platt scaling fitted on dev);
the recording's score is its highest segment score. Band thresholds (`bands` in the config) are
placeholders until aligned with the face module.

## Privacy

Uploaded audio is processed in memory; it is never written to disk or logged. Only the hash,
scores and timestamp are returned. Retraining on user audio would need explicit consent to keep it.

## The "real" checklist

- Every number in `results/REPORT_DRAFT.md` is read from generated results files.
- Model selection, calibration and thresholds use dev only; eval and Urdu sets are scored once.
- Results that look bad are reported as they are.
- Dataset licences are recorded per clip in the manifest; the non-commercial Urdu set is flagged.
