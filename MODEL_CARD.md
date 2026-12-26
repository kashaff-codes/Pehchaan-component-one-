# Model card: `pehchaan-voice-0.3`

**What it is for.** Screening a voice recording (call recording, voice note) for signs that the speech was
produced by text-to-speech or voice conversion, to trigger out-of-band verification before someone acts on
a voice request (vishing defence). It is a screening tool, never proof, and never the sole basis for a
decision against a person. Inconclusive results go to a human.

**What it is not for.** Identifying who is speaking; detecting replayed recordings or partial (spliced)
fakes; legal determinations.

**Models.** Three were trained and compared (results in `results/REPORT_DRAFT.md`):
1. LFCC (20 + Δ + ΔΔ, mean/std, 120 features) + Random Forest (300 trees, balanced class weights).
2. AASIST (raw waveform, fixed sinc filter bank, spectro-temporal graph attention), trained from scratch.
3. XLS-R 300M (multilingual wav2vec 2.0) + AASIST back end. The top 4 of XLS-R's 24 transformer layers
   are fine-tuned; the lower layers stay frozen (fits an 8 GB GPU).
A fourth row, a logistic-regression fusion of the three, is reported for analysis but never deployed.
The deployed model is the single model with the lowest dev EER (`models/pehchaan-voice-0.3/deployed.json`).
Phone-band (8 kHz) audio gets its own calibration, picked by a bandwidth detector (`scripts/channel_calibration.py`).
v0.3 continues from v0.2's weights; its checkpoint and Platt calibration use dev plus a validation tenth of the modern TTS clips; the output score is the calibrated probability of synthetic speech at
equal priors; a recording's score is its highest 4-second segment score.

**Training data.** ASVspoof 5 training partition (attacks A01–A08), ODC-By 1.0. This version uses all
utterances in `flac_T_aa.tar` (one of the five training archives); exact counts are in the manifest and
report. Plus 6 of the 17 LUMS Urdu speakers (`scripts/urdu_split.py`), so the Urdu test uses only the other 11.
Augmentation: codec round trips (Opus, AMR, MP3), 8 kHz band limiting, noise, reverberation, gain and speed
changes. v0.3 adds synthetic speech from Microsoft neural voices (edge-tts), Piper and Meta MMS-TTS
(English, Urdu, Hindi; `scripts/make_modern_tts.py`), up to three 4 s windows per clip. EnCodec augmentation was tried and dropped because it made every result worse (`results/ablation.csv`).

**Evaluation data.** ASVspoof 5 dev (A09–A16) for selection, calibration and thresholds; ASVspoof 5 eval
(A17–A32, unseen attacks, codec conditions C01–C11) and the LUMS Urdu deepfake set (Tacotron, VITS;
CC BY-NC 4.0, non-commercial; 11 held-out speakers) for testing.

**Known limits (see report for numbers).** Performance drops on unseen attacks, on adversarial attacks
(A18, A20, A23, A27, A30–A32), on 8 kHz phone codecs and on neural codecs (EnCodec, C04/C07). Subgroup false-positive rates by gender and language are reported with 95% CIs. This version was
trained on about a fifth of the ASVspoof 5 training set, limited by download bandwidth; it is a research
prototype. v0.3 catches far more modern TTS (Google TTS and Kokoro, never trained on: 32% -> 91% of files)
but raises false alarms on real English speech (file level 1.5% -> 4.2%) and the ASVspoof 5 eval EER (4.3% -> 4.8%);
commercial cloning services are untested (`results/modern_tts_eval.json`). `results/ablation.csv` shows what each change from v0.1 did.

**Licences.** ASVspoof 5: ODC-By 1.0 (attribution; speakers' personality/privacy rights not covered).
LUMS Urdu: CC BY-NC 4.0 (non-commercial only); 6 speakers used for training, 11 for testing. A commercial version must
retrain/test its Urdu part on licensed or consented speech.

**Privacy.** The API processes audio in memory and does not store or log it; it returns only the hash,
scores and timestamp.
