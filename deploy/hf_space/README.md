---
title: Pehchaan Voice Check
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Screens a voice clip for signs of AI generation
---

# Pehchaan voice check

Upload or record a voice clip; Pehchaan scores it for signs of AI generation (cloned or synthetic
speech), as a defence against voice phishing. **A screening result, not proof.**

- Model: `pehchaan-voice-0.2`, XLS-R 300M (top 4 layers fine-tuned) with an AASIST back end,
  trained on ASVspoof 5 plus six Urdu speakers, Platt-calibrated on dev, with a separate
  calibration for phone-band audio.
- Web page at `/`, JSON API at `/v1/voice/check` (POST a file), Swagger at `/docs`.
- Audio is processed in memory and never stored or logged. Runs on a free CPU, so expect a few
  seconds per clip.

Source, model card and report: https://github.com/kashaff-codes/Pehchaan-component-one-

CSC-407 Information Security, Bahria University Karachi. Kashaf Fatima and Muntaha Jabbar.
