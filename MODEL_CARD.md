# Model card: `pehchaan-voice-0.1`

**What it is for.** Screening a voice recording (call recording, voice note) for signs that the speech was
produced by text-to-speech or voice conversion, to trigger out-of-band verification before someone acts on
a voice request (vishing defence). It is a screening tool, never proof, and never the sole basis for a
decision against a person. Inconclusive results go to a human.

**What it is not for.** Identifying who is speaking; detecting replayed recordings or partial (spliced)
fakes; legal determinations.

**Models.** Three were trained and compared (results in `results/REPORT_DRAFT.md`):
1. LFCC (20 + Δ + ΔΔ, mean/std, 120 features) + Random Forest (300 trees, balanced class weights).
2. AASIST (raw waveform, fixed sinc filter bank, spectro-temporal graph attention), trained from scratch.
3. XLS-R 300M (multilingual wav2vec 2.0) + AASIST back end. In this version the XLS-R front end is
   **frozen** (learnable weighted sum of its layers) to fit an 8 GB GPU and a time-boxed run.
The deployed model is the one with the lowest dev EER (`models/pehchaan-voice-0.1/deployed.json`).
Scores are Platt-calibrated on dev; the output score is the calibrated probability of synthetic speech at
equal priors; a recording's score is its highest 4-second segment score.

**Training data.** ASVspoof 5 training partition (attacks A01–A08), ODC-By 1.0. This version uses the
utterances contained in the downloaded prefix of `flac_T_aa.tar`; exact counts are in the manifest and
report. Augmentation: codec round trips (Opus, MP3; AMR when the local ffmpeg has it), 8 kHz band
limiting, noise, reverberation, gain and speed changes.

**Evaluation data.** ASVspoof 5 dev (A09–A16) for selection, calibration and thresholds; ASVspoof 5 eval
(A17–A32, unseen attacks, codec conditions C01–C11) and the LUMS Urdu deepfake set (Tacotron, VITS;
CC BY-NC 4.0, non-commercial) touched once for testing.

**Known limits (see report for numbers).** Performance drops on unseen attacks, on adversarial attacks
(A18, A20, A23, A27, A30–A32), on 8 kHz phone codecs, and on Urdu speech, which none of the models saw in
training. Subgroup false-positive rates by gender and language are reported with 95% CIs. This version was
trained on a subset limited by download bandwidth and with short training budgets; it is a research
prototype.

**Licences.** ASVspoof 5: ODC-By 1.0 (attribution; speakers' personality/privacy rights not covered).
LUMS Urdu: CC BY-NC 4.0 (non-commercial only); used here only for testing. A commercial version must
retrain/test its Urdu part on licensed or consented speech.

**Privacy.** The API processes audio in memory and does not store or log it; it returns only the hash,
scores and timestamp.
