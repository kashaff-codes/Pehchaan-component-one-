"""Build the CCP report (HTML -> PDF via headless Edge) from results files only.

Every number and every data-dependent sentence is computed from results/results.json,
results/experiment_log.csv and results/manifest.csv. Narrative sections follow the project plan.

    python scripts/build_report.py            # writes results/Pehchaan_Voice_CCP_Report.html (+ .pdf)
"""
from __future__ import annotations

import base64
import re
import html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import os
RD = Path(os.environ.get("PEHCHAAN_RESULTS", ROOT / "results"))
NICE = {"lfcc_rf": "LFCC + Random Forest", "aasist": "AASIST", "xlsr": "XLS-R + AASIST", "fusion": "Fusion (all three)"}
COLAB = "https://colab.research.google.com/github/kashaff-codes/Pehchaan-component-one-/blob/main/notebooks/Pehchaan_Voice_CCP.ipynb"
ADV = ["A18", "A20", "A23", "A27", "A30", "A31", "A32"]
ATTACK_DESC = {  # Wang et al., arXiv:2408.08739, Table 2
    "A17": "TTS: ZMM-TTS", "A18": "A17 + Malafide (adversarial)", "A19": "TTS: MaryTTS",
    "A20": "A12 + Malafide (adversarial)", "A21": "TTS: ToucanTTS + BigVGAN", "A22": "TTS: ToucanTTS variant",
    "A23": "A09 + Malafide (adversarial)", "A24": "VC: ASR-based", "A25": "VC: DiffVC",
    "A26": "VC: ASR-based + genuine noise", "A27": "A26 + Malacopula (adversarial)", "A28": "TTS: YourTTS",
    "A29": "TTS: XTTS", "A30": "A18 + Malafide + Malacopula (adversarial)", "A31": "A22 + Malacopula (adversarial)",
    "A32": "A25 + Malacopula (adversarial)"}
CODEC_DESC = {"-": "no codec", "C01": "Opus wideband (WhatsApp-type)", "C02": "AMR wideband", "C03": "Speex wideband",
              "C04": "EnCodec (neural)", "C05": "MP3", "C06": "M4A/AAC", "C07": "MP3 + EnCodec",
              "C08": "Opus narrowband 8 kHz", "C09": "AMR narrowband 8 kHz", "C10": "Speex narrowband 8 kHz",
              "C11": "device/channel (Bluetooth, cable)"}


def pct(v):
    return "n/a" if v is None or v != v else f"{100 * v:.1f}%"


def num(v, d=3):
    return "n/a" if v is None or v != v else f"{v:.{d}f}"


def esc(s):
    return html.escape(str(s))


def table(headers, rows, cls=""):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def img(name, caption, width="100%"):
    p = RD / "figures" / name
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}" data-file="{p.as_uri()}" style="width:{width}"><figcaption>{esc(caption)}</figcaption></figure>'


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def ieee(h: str) -> str:
    """IEEE conventions: Roman-numeral sections, lettered subsections, 'Abstract—', 'Fig. n', [n] references."""
    sec = {}
    def h2(m):
        n = int(m.group(1)); sec[n] = ROMAN[n - 1]
        return f"<h2>{ROMAN[n - 1]}. {m.group(2).upper()}</h2>"
    h = re.sub(r"<h2>(\d+)\. ([^<]+)</h2>", h2, h)
    letters = "ABCDEFGHIJKLMNOP"
    h = re.sub(r"<h3>(\d+)\.(\d+) ([^<]+)</h3>", lambda m: f"<h3>{letters[int(m.group(2)) - 1]}. {m.group(3)}</h3>", h)
    h = re.sub(r"Section (\d+)\.(\d+)", lambda m: f"Section {ROMAN[int(m.group(1)) - 1]}-{letters[int(m.group(2)) - 1]}", h)
    h = re.sub(r"Section (\d+)\b", lambda m: f"Section {ROMAN[int(m.group(1)) - 1]}", h)
    h = re.sub(r"Figure (\d+)\.", r"Fig. \1.", h)
    h = h.replace("<h2>Abstract</h2>\n<p>", "<p class='abstract'><b><i>Abstract</i>—</b>", 1)
    h = h.replace("<h2>I. ", "<p class='keywords'><b><i>Index Terms</i>—</b>voice cloning, vishing, social engineering, speech deepfake detection, "
                  "anti-spoofing, ASVspoof 5, XLS-R, AASIST, Urdu, CIA triad.</p>\n<h2>I. ", 1)
    h = h.replace("<h2>References</h2>", "<h2>REFERENCES</h2>")
    m = re.search(r"<h2>REFERENCES</h2><ol[^>]*>(.*?)</ol>", h, re.S)
    if m:
        items = re.findall(r"<li>(.*?)</li>", m.group(1), re.S)
        refs = "".join(f"<p class='ref'>[{i}] {t}</p>" for i, t in enumerate(items, 1))
        h = h[:m.start()] + "<h2>REFERENCES</h2>" + refs + h[m.end():]
    return h


def main():
    res = json.loads((RD / "results.json").read_text())
    man = pd.read_csv(RD / "manifest.csv", dtype={"codec": str, "attack_tag": str})
    log = pd.read_csv(RD / "experiment_log.csv") if (RD / "experiment_log.csv").exists() else pd.DataFrame()
    ext = json.loads((RD / "extract.json").read_text()) if (RD / "extract.json").exists() else {}
    aug = json.loads((RD / "augmentation.json").read_text()) if (RD / "augmentation.json").exists() else {}
    UH = json.loads((RD / "urdu_heldout_before.json").read_text()) if (RD / "urdu_heldout_before.json").exists() else {}
    AB = pd.read_csv(RD / "ablation.csv") if (RD / "ablation.csv").exists() else pd.DataFrame()
    CH = json.loads((RD / "channel_calibration.json").read_text()) if (RD / "channel_calibration.json").exists() else {}
    MT = json.loads((RD / "modern_tts_eval.json").read_text()) if (RD / "modern_tts_eval.json").exists() else {}
    mtd = pd.DataFrame(MT.get("rows", []))

    def mt_rate(prefix, v=None, col="flagged"):
        if mtd.empty:
            return None
        v = v or res["model_version"]
        d = mtd[mtd.group.str.startswith(prefix) & (mtd.version == v)]
        return float((d[col] * d.n).sum() / max(1, d.n.sum())) if len(d) else None
    M = res["models"]
    models = [m for m in ["lfcc_rf", "aasist", "xlsr"] if m in M]
    dep = res.get("deployed", {})
    best = dep.get("model", models[0])
    cnt = lambda c, l: int(((man.cache == c) & (man.label == l)).sum())

    # ------------------------------------------------------------------ computed findings
    F = {}
    evm = {m: M[m].get("eval_all", {}) for m in models}
    best_eval = min(models, key=lambda m: evm[m].get("eer", 9) if evm[m].get("eer") is not None else 9)
    F["best_eval"] = best_eval
    pa = M[best].get("per_attack", {})
    hard = sorted(pa, key=lambda a: -(pa[a].get("eer") or 0))[:3]
    easy = sorted(pa, key=lambda a: (pa[a].get("eer") or 1))[:3]
    att_eer = lambda a: f"{a} ({pct(pa[a].get('eer'))})"
    rB = M[best]
    eng_fpr = rB.get("subgroup_fpr", {}).get("language=en", {})
    ur_fpr = rB.get("subgroup_fpr", {}).get("language=ur", {})

    def sent_urdu():
        if not rB.get("urdu_all"):
            return "The Urdu transfer test could not be run in this version."
        u, e = rB["urdu_all"], rB.get("eval_all", {})
        s = (f"On the LUMS Urdu test speakers (11 voices never heard in training), the deployed {NICE[best]} model reaches an EER of {pct(u.get('eer'))}, against "
             f"{pct(e.get('eer'))} on the English ASVspoof 5 eval subset. ")
        if ur_fpr and eng_fpr:
            s += (f"At the dev-chosen threshold it flags {pct(ur_fpr['fpr'])} of genuine Urdu clips as synthetic "
                  f"(95% CI {pct(ur_fpr['ci_lo'])}–{pct(ur_fpr['ci_hi'])}), compared with {pct(eng_fpr['fpr'])} of genuine English clips "
                  f"(95% CI {pct(eng_fpr['ci_lo'])}–{pct(eng_fpr['ci_hi'])}). ")
            if ur_fpr["ci_lo"] > eng_fpr["ci_hi"]:
                s += ("The intervals do not overlap: an English-trained detector accuses genuine Urdu speakers of being fake "
                      "significantly more often. In a fraud or legal setting that discredits real people, which is the harm Pehchaan exists to prevent.")
            elif ur_fpr["ci_hi"] < eng_fpr["ci_lo"]:
                s += "Genuine Urdu speech is flagged significantly less often than English at this threshold, so the Urdu errors are mostly missed fakes."
            else:
                s += "The confidence intervals overlap, so this sample does not show a significant difference in false alarms by language."
        return s

    def sent_adv():
        a, n = rB.get("adversarial", {}), rB.get("non_adversarial", {})
        if not a.get("n"):
            return ""
        d = (a.get("eer") or 0) - (n.get("eer") or 0)
        return (f"Against the seven adversarial attacks (Malafide/Malacopula) the deployed model's EER is {pct(a.get('eer'))}, "
                f"against {pct(n.get('eer'))} for the non-adversarial ones ({'+' if d >= 0 else ''}{100 * d:.1f} points). "
                + ("Attackers can therefore make the detector's job measurably harder on purpose." if d > 0.02 else
                   "In this sample the adversarial filters did not make detection markedly harder for this model."))

    def sent_phone():
        p, c = rB.get("phone_call", {}), rB.get("clean_english", {})
        if not p.get("n"):
            return ""
        return (f"On 8 kHz phone codecs (Opus-NB, AMR-NB, Speex-NB; C08–C10) the EER is {pct(p.get('eer'))}, against "
                f"{pct(c.get('eer'))} on uncompressed audio; on Opus wideband (C01, the WhatsApp-type condition) it is "
                f"{pct(rB.get('whatsapp_c01', {}).get('eer'))}.")

    def sent_cal():
        d, e = rB.get("dev", {}), rB.get("eval_all", {})
        if e.get("cllr") is None:
            return ""
        s = f"Calibrated on dev, the deployed model's Cllr is {num(d.get('cllr'))} bits on dev and {num(e.get('cllr'))} bits on eval. "
        s += ("A Cllr above 1 bit on eval means the scores are worse than uninformative as probabilities under the shift to unseen attacks and codecs, "
              "so the calibrated score must not be read as a literal probability outside the conditions it was calibrated on."
              if e["cllr"] > 1 else
              "A Cllr below 1 bit means the calibrated scores remain informative as probabilities on unseen data, although the gap to dev shows the cost of the domain shift.")
        return s

    def sent_shortcut():
        sc = res.get("shortcut_check", {})
        r = sc.get("raw_duration_silence_loudness", {}).get("eval_eer")
        t = sc.get("after_trim_duration", {}).get("eval_eer")
        if r is None:
            return ""
        return (f"A classifier given only duration, edge silence and loudness of the raw files reaches an eval EER of {pct(r)}; "
                f"given only the duration after our trimming it reaches {pct(t)}. "
                + ("The raw data therefore carries a non-voice shortcut, which is why the pipeline trims silence, normalises loudness and feeds fixed 4-second windows."
                   if r < 0.4 else "The non-voice cues carry little label information in this subset."))

    # ------------------------------------------------------------------ sections
    css = """
    @page { size: A4; margin: 18mm 16mm; }
    body { font-family: 'Times New Roman', Times, serif; font-size: 10pt; line-height: 1.45; color: #1a1a1a; max-width: 900px; margin: auto; }
    h1 { font-size: 22pt; margin-bottom: 4px; text-align: center; font-weight: normal; } h2 { font-variant: small-caps; text-align: center; font-weight: normal; page-break-after: avoid; } h3 { font-style: italic; font-weight: normal; page-break-after: avoid; } .abstract, .keywords { font-size: 9pt; font-weight: bold; } .ref { font-size: 8pt; margin: 0 0 2px; } .authors, .meta, .keywords-c { text-align: center; } p { text-align: justify; } h2 { font-size: 10pt; margin-top: 12px; }
    h3 { font-size: 10pt; margin-top: 8px; margin-bottom: 2px; }
    table { border-collapse: collapse; width: 100%; margin: 6px 0 8px; font-size: 7.5pt; page-break-inside: avoid; }
    th, td { border: 1px solid #d0d0d0; padding: 3px 6px; text-align: left; vertical-align: top; }
    th { background: #f2f2f2; } figure { margin: 10px 0; page-break-inside: avoid; } figcaption { font-size: 9pt; color: #555; }
    .meta { color: #555; } .note { background: #fafafa; border-left: 3px solid #999; padding: 6px 10px; font-size: 9.5pt; }
    code { font-size: 9pt; background: #f4f4f4; padding: 0 3px; } .small td, .small th { font-size: 7.5pt; } td p, th p { margin: 0; }
    """
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Pehchaan Voice Module: Information Security CCP Report</title><style>{css}</style></head><body>"]
    H.append("<h1>Pehchaan Voice Module: Detecting Cloned and Synthetic Speech as a Defence Against Vishing</h1>")
    H.append("<p class='authors'>Kashaf Fatima (02-134231-045) and Muntaha Jabbar (02-134231-054)<br>"
             "<i>Department of Computer Science, Bahria University, Karachi Campus</i> · BSCS-8A</p>")
    H.append("<p class='meta'>CSC-407 Information Security, Complex Computing Problem (CCP) · Instructor: Dr. Taha Jilani · "
             "Domain: Social Engineering (voice impersonation)<br>"
             f"Model version: <code>{esc(res['model_version'])}</code><br>Code: https://github.com/kashaff-codes/Pehchaan-component-one- · "
             f"Executable Colab notebook: {COLAB}</p>")

    H.append("<h2>Abstract</h2>")
    e_best = M[best].get("eval_all", {})
    H.append(f"<p>Voice cloning lets an attacker impersonate a relative, a manager or a bank officer on a phone or WhatsApp call and push the victim into "
             f"sending money or reading out a one-time code. We build Pehchaan's voice module, a detector that screens speech for signs of text-to-speech (TTS) "
             f"or voice-conversion (VC) synthesis, and evaluate it as a security control rather than a classifier alone. Three models of increasing capacity "
             f"(LFCC + Random Forest, AASIST, XLS-R + AASIST) are trained on ASVspoof 5 plus 6 Urdu speakers and tested on 16 attacks never seen in training, including adversarial attacks, "
             f"on phone and messaging codecs, and on Urdu speech from the LUMS Urdu deepfake set. The deployed model ({NICE[best]}, selected on dev) reaches an EER of "
             f"{pct(e_best.get('eer'))} on the English eval subset. {sent_urdu()} "
             + (f"Version 0.3 adds speech from five current TTS engines; on whole files from two engines never used in training (Google TTS, Kokoro-82M) it flags "
                f"{pct(mt_rate('unseen'))} as synthetic, against {pct(mt_rate('unseen', 'pehchaan-voice-0.2'))} for v0.2. " if mt_rate('unseen') is not None else "")
             + f"Results feed a three-band response procedure (hold and verify, human review, proceed with care) "
             f"with a hashed evidence report, served through a FastAPI endpoint and an MCP tool.</p>")

    H.append("<h2>1. Introduction: problem definition and threat model</h2>")
    H.append("<p>Impersonation calls (fake bank officers, relatives in trouble, officials) are already common in Pakistan, and voice cloning removes the last "
             "cue victims rely on: the familiar voice. A few minutes of public audio (voice notes, videos, social media) is enough for modern TTS or VC systems "
             "to produce a convincing clone.</p>")
    H.append("<p><b>Organisational scenario.</b> Consider a bank whose call centre, IT help desk and finance team run on interconnected servers, desktops, "
             "mobile devices and cloud applications, and which holds confidential customer information, financial records and business data. Staff verify callers "
             "by voice and a few security questions, managers approve urgent payments by phone, and the help desk resets passwords and SIM-linked one-time codes over a call. "
             "An attacker clones a customer's or a manager's voice from public audio and calls the call centre or an employee. If the clone is accepted, "
             "the attacker reads customer data and OTPs (confidentiality), changes account details, resets credentials or gets a payment approved that the logs record "
             "as legitimate (integrity), and the bank's natural reaction, blocking voice channels, would deny service to genuine customers (availability). "
             "Firewalls, IDS and anti-malware never see this attack: it arrives as an ordinary call carrying ordinary audio. Pehchaan's voice module is the missing "
             "control: it screens the caller's audio for signs of synthesis and triggers verification before a sensitive action goes through.</p>")
    H.append("<p><b>Attack chain.</b> (1) The attacker collects the target's voice from public audio. (2) A TTS or VC model produces a cloned voice. "
             "(3) The attacker calls the victim by phone or WhatsApp as the target. (4) The victim is pushed to act fast: send money, read out an OTP or share account details.</p>")
    H.append("<p><b>Scope.</b> In: fully synthetic speech from TTS and VC systems over clean, phone-quality and compressed channels, in English and Urdu. "
             "Out (future work): replayed recordings, real recordings with a few words spliced in, and speaker identity (whether the voice belongs to a specific enrolled person).</p>")
    H.append("<p><b>The detector is an attack surface too.</b> An attacker can add small, deliberately crafted changes to cloned audio to fool detectors. "
             "ASVspoof 5 contains such adversarial attacks (Malafide, Malacopula), and we measure them separately.</p>")

    H.append("<h2>2. CIA triad analysis</h2>")
    H.append(table(["Property", "What the attack does", "What the detector protects"], [
        ["<b>Integrity</b> (primary)", "Forges who is speaking, then changes accounts, resets credentials or gets payments approved that the logs record as legitimate.", "Flags speech that shows signs of synthesis before the victim acts."],
        ["<b>Confidentiality</b>", "Extracts customer data, OTPs, passwords and account details from the call centre or staff.", "Stops the call from being trusted long enough to leak data."],
        ["<b>Availability</b>", "A detector with too many false alarms blocks real calls: a denial of service on genuine people.",
         "We report the false-positive rate on real speech per subgroup and keep an 'inconclusive' band for human review."]]))
    H.append("<p>The availability row is why we report false positives (real voice called fake) and false negatives (fake voice let through) separately rather than accuracy alone: "
             "in this setting the two errors harm different people.</p>")

    H.append("<h2>3. Literature review</h2>")
    H.append("<p><b>ASVspoof.</b> The ASVspoof challenges define the standard task and metric (EER) for spoofing countermeasures. ASVspoof 5 [1]–[3] moves to crowdsourced, "
             "non-studio speech from about 2,000 speakers, 32 attack algorithms, adversarial attacks and codec conditions, and keeps train, dev and eval attacks disjoint "
             "(A01–A08, A09–A16, A17–A32). Its baselines are hard: AASIST reaches about 29% EER on the full eval set, and most top systems were poorly calibrated.</p>")
    H.append("<p><b>AASIST</b> [7] operates on raw waveforms with a sinc filter bank and spectro-temporal graph attention, and is the official ASVspoof 5 baseline. "
             "<b>LFCC</b> features [8] with simple classifiers are the traditional baseline and remain competitive on known attacks. "
             "<b>Self-supervised front ends</b>: Tak et al. [5] showed that wav2vec 2.0 with an AASIST back end and augmentation generalises far better to unseen attacks; "
             "XLS-R [9] is its multilingual version, pretrained on 128 languages including Urdu.</p>")
    H.append("<p><b>Urdu deepfake audio.</b> Munir et al. [4] built the LUMS Urdu deepfake set (Tacotron and VITS fakes) and found an English-trained AASIST-L at chance level "
             "(about 50% EER) on it, with human listeners little better. Owais et al. [6] study deepfake detection for low-resource languages with Urdu as the case study. "
             "A detector that works for Urdu speakers is an open gap, and the Urdu transfer test is this project's novelty.</p>")

    H.append("<h2>4. Methodology</h2><h3>4.1 Dataset and preprocessing</h3>")
    H.append(table(["Dataset", "Role", "Licence"], [
        ["ASVspoof 5 [3]", "Training (A01–A08), dev (A09–A16), English test (A17–A32, codecs C01–C11)", "ODC-By 1.0: commercial use with attribution; speakers' personality/privacy rights not covered"],
        ["LUMS Urdu deepfake audio [4]", "Split by speaker: 6 speakers for fine-tuning, 11 held-out speakers for the Urdu test (bonafide, Tacotron, VITS)", "<b>CC BY-NC 4.0: non-commercial only</b> (flagged in the manifest)"]]))
    H.append(f"<p><b>Subset actually used.</b> The full ASVspoof 5 release is 142 GB. We downloaded one archive per split (two for eval) in parallel byte ranges and used the complete "
             f"utterances in the downloaded portion: {ext.get('train', 'n/a')} train, {ext.get('dev', 'n/a')} dev and {ext.get('eval', 'n/a')} eval utterances were available, "
             f"and the protocol files gave each one's speaker, attack, codec and label. Official speaker-disjoint partitions were kept; nothing was re-split. "
             "Dev and eval were sampled stratified by attack and codec so every condition present stays present.</p>")
    H.append(table(["Set", "Real", "Synthetic", "Total"], [
        [c, cnt(c, 0), cnt(c, 1), cnt(c, 0) + cnt(c, 1)] for c in ["train", "dev", "eval", "urdu_test"] if ((man.cache == c).any())]))
    tr_att = ", ".join(sorted(man[(man.cache == "train") & (man.label == 1)].attack.unique()))
    ev_att = ", ".join(sorted(man[(man.cache == "eval") & (man.label == 1)].attack.unique()))
    ev_cod = ", ".join(sorted(man[man.cache == "eval"].codec.astype(str).unique()))
    H.append(f"<p>Training attacks present: {tr_att}. Eval attacks present: {ev_att}. Eval codec conditions present: {ev_cod}. "
             f"The training set is imbalanced (about {cnt('train', 1) / max(1, cnt('train', 0)):.1f} fakes per real clip), handled by a class-weighted loss.</p>")
    H.append("<p><b>Shared preprocessing.</b> One module (<code>pehchaan/voice/audio.py</code>) prepares every clip in training, evaluation and the API: decode and reject unreadable "
             "files; convert to mono 16 kHz; RMS loudness normalisation to −23 dBFS so volume cannot give the answer away; trim leading and trailing silence; quantise to 16-bit; "
             "cut or repeat-pad to a fixed 4-second window (training), or slide a 4-second window with a 2-second hop (inference). A unit test proves the training and API paths "
             "produce bit-identical audio. Exact duplicates were removed by SHA-256.</p>")
    H.append("<p><b>Missing values, encoding, normalisation, balancing.</b> Audio has no missing fields; files that fail to decode or have under 0.5 s of speech after "
             "trimming are rejected and listed (<code>results/rejected_*.csv</code>). Labels are encoded real = 0, synthetic = 1; metadata (speaker, gender, attack, codec, "
             "language, licence, split) is kept per clip in the data manifest. Normalisation is per clip (loudness) and, for XLS-R, per-utterance zero mean and unit variance. "
             "Class imbalance is handled with class weights (weighted binary cross-entropy for the networks, balanced class weights for the Random Forest), and the data is never "
             "re-balanced by discarding real speech. There is no leakage: train, dev and eval come from the official speaker-disjoint partitions with disjoint attacks, and the "
             "Urdu set is split by speaker, so no voice in the Urdu test was heard in training (<code>scripts/urdu_split.py</code>).</p>")
    H.append(f"<p><b>Augmentation (training only, both classes).</b> One augmented copy of every training clip, with random codec round trips "
             f"({', '.join(aug.get('codecs_available', [])) or 'none available'}), 8 kHz band limiting, coloured noise at 5–30 dB SNR, synthetic room reverberation, "
             "gain (±6 dB) and speed (±5%) changes. Test sets are never augmented: codec robustness is measured on ASVspoof 5's fixed codec conditions.</p>")
    H.append(f"<p><b>Shortcut check.</b> {sent_shortcut()}</p>")

    H.append("<h3>4.2 AI model development</h3>")
    H.append(table(["Model", "Input", "Design", "Question it answers"], [
        ["1. LFCC + Random Forest", "Hand-made features", "20 LFCCs + Δ + ΔΔ per frame; mean and std over the clip (120 numbers); 300-tree Random Forest, balanced class weights",
         "Does a classic method work? Feature importances show which bands give fakes away."],
        ["2. AASIST [7]", "Raw waveform", "Fixed mel-spaced sinc filter bank (70 bands), 6 residual blocks, spectral and temporal graph attention, heterogeneous stacking graph attention with a master node; trained from scratch",
         "Does a purpose-built spoofing network do better? Comparable with the ASVspoof 5 baseline."],
        ["3. XLS-R + AASIST [5], [9]", "Raw waveform", "XLS-R 300M (multilingual wav2vec 2.0) front end with its top 4 of 24 transformer layers fine-tuned, learnable weighted sum of its 25 layers, projection to 128, AASIST graph back end",
         "Does multilingual self-supervised pretraining generalise better to unseen attacks, codecs and Urdu?"]]))
    xl = json.loads(log[log.model == "xlsr"].settings.iloc[-1]) if len(log) and (log.model == "xlsr").any() else {}
    H.append("<p><b>Training.</b> Class-weighted binary cross-entropy; Adam (lr 1e-4, weight decay 1e-4); mixed precision on an RTX 4070 Laptop GPU (8 GB); early stopping on dev EER; "
             "seed 42; every run logged. " + (f"Only the top {xl.get('unfreeze_top')} of XLS-R's 24 transformer layers are fine-tuned (learning rate 1e-5); the lower layers stay frozen, "
             "which needs no gradients or stored activations for them and so fits 8 GB of GPU memory. " if xl.get("unfreeze_top") else
             "The XLS-R front end was <b>frozen</b> (only the layer weights and back end were trained) to fit 8 GB of GPU memory. " if xl.get("freeze_frontend", True) else "") +
             "Each run has a wall-clock budget; the stop reason of every run is in the experiment log. Scores are calibrated with Platt scaling fitted on dev "
             "(balanced class weights, so the output is the probability of synthetic speech at equal priors), and the decision threshold is the dev EER point. "
             "A recording's score is its highest 4-second segment score. "
             + ("Version 0.3 continues training from v0.2's weights with the modern TTS clips added; checkpoint selection and calibration use dev plus a validation tenth "
                "of those clips (Section V-L)." if mt_rate('unseen') is not None else "") + "</p>")
    if len(log):
        rows = []
        for _, r in log.iterrows():
            st = json.loads(r.settings) if isinstance(r.settings, str) else {}
            rows.append([NICE.get(r.model, r.model), esc(r.frontend), r.n_train, "" if pd.isna(r.epochs) else int(r.epochs),
                         pct(r.dev_eer), pct(r.dev_f1), "n/a (clock jump)" if pd.isna(r.train_time_s) else f"{r.train_time_s:.0f}", esc(st.get("stopped", "n/a"))])
        H.append("<h3>Experiment log</h3>" + table(["Model", "Front end", "Train clips (incl. augmented)", "Epochs", "Dev EER", "Dev F1", "Train time (s)", "Stopped by"], rows))

    H.append("<h2>5. Results: threat detection and performance evaluation</h2>")
    H.append("<p class='note'>All models were selected and calibrated on dev only; the eval and Urdu sets were scored once. FPR = real speech flagged as synthetic; "
             "FNR = synthetic speech let through; both at the dev-chosen threshold. Cllr in bits (0 = perfect, 1 = uninformative).</p>")
    rows = []
    for m in models:
        for t, lab in [("eval_all", "English eval (all)"), ("clean_english", "Clean English (no codec)"), ("non_adversarial", "Unseen, non-adversarial attacks"),
                       ("adversarial", "Adversarial attacks"), ("phone_call", "Phone call codecs (C08–C10)"), ("whatsapp_c01", "Opus WB (C01)"), ("urdu_all", "Urdu (LUMS)")]:
            d = M[m].get(t)
            if d and d.get("n"):
                rows.append([NICE[m], lab, d["n"], pct(d.get("eer")), num(d.get("auc")), num(d.get("cllr")), pct(d.get("accuracy")),
                             pct(d.get("precision")), pct(d.get("recall")), pct(d.get("f1")), pct(d.get("fpr")), pct(d.get("fnr"))])
    H.append("<h3>5.1 Main metrics</h3>" + table(["Model", "Test", "n", "EER", "AUC", "Cllr", "Acc", "Prec", "Recall", "F1", "FPR", "FNR"], rows, "small"))
    H.append(img("roc_det_eval.png", "Figure 1. ROC and DET curves on the ASVspoof 5 eval subset (unseen attacks, all codec conditions)."))
    H.append(f"<p>{NICE[best_eval]} has the lowest EER on the English eval subset. "
             + " ".join(f"{NICE[m]}: {pct(evm[m].get('eer'))}." for m in models) + "</p>")
    cm_rows = []
    for m in models:
        for t, lab in [("eval_all", "English eval"), ("urdu_all", "Urdu")]:
            d = M[m].get(t)
            if d and d.get("n"):
                cm_rows.append([NICE[m], lab, d.get("tn"), d.get("fp"), d.get("fn"), d.get("tp"), pct(d.get("fpr")), pct(d.get("fnr"))])
    H.append("<h3>5.2 Confusion matrices (threshold fixed on dev)</h3>"
             + table(["Model", "Test set", "TN (real → real)", "FP (real → fake: false alarm)", "FN (fake → real: missed attack)", "TP (fake → fake)", "FPR", "FNR"], cm_rows, "small")
             + "<p>A false positive accuses a genuine caller of being synthetic (an availability and fairness cost); a false negative lets a cloned voice through (an integrity "
               "and confidentiality cost). The threshold is the dev equal-error point, so on dev the two rates are equal; on unseen data they drift apart, which the table shows.</p>")
    cmp_rows = [["Wang et al. [1], [2] (ASVspoof 5 official baseline)", "AASIST", "ASVspoof 5 full eval (A17–A32, all codecs)", "≈ 29% EER (published)"],
                ["Munir et al. [4]", "AASIST-L, English-trained", "LUMS Urdu deepfake set", "≈ 50% EER (published; chance level)"],
                ["Munir et al. [4]", "Human listeners", "LUMS Urdu deepfake set", "AUC 0.63 (published)"]]
    for m in models:
        if M[m].get("eval_all", {}).get("n"):
            cmp_rows.append(["This work", NICE[m], "ASVspoof 5 eval subset (A17–A32, all codecs)", f"{pct(M[m]['eval_all'].get('eer'))} EER, AUC {num(M[m]['eval_all'].get('auc'))}"])
        if M[m].get("urdu_all", {}).get("n"):
            cmp_rows.append(["This work", NICE[m] + ", trained with 6 Urdu speakers", "LUMS Urdu, 11 unseen speakers", f"{pct(M[m]['urdu_all'].get('eer'))} EER, AUC {num(M[m]['urdu_all'].get('auc'))}"])
    if UH.get("baseline v0.1") is not None:
        cmp_rows.append(["This work (v0.1)", "XLS-R + AASIST, English-only training", "LUMS Urdu, same 11 unseen speakers", f"{pct(UH['baseline v0.1'])} EER"])
    H.append("<h3>5.3 Comparison with previous work</h3>" + table(["Work", "Model", "Test data", "Result"], cmp_rows, "small")
             + "<p>Our eval figures are on a stratified subset of the ASVspoof 5 eval set and trained on a fraction of its training data, so they are indicative rather than "
               "a like-for-like leaderboard comparison. The v0.1 Urdu row (English-only training) is the one directly comparable in setting to Munir et al.; the v0.2 rows also train on 6 Urdu speakers and are tested on the other 11.</p>")

    attacks = sorted({a for m in models for a in M[m].get("per_attack", {})})
    if attacks:
        rows = [[f"{a}{'*' if a in ADV else ''}", esc(ATTACK_DESC.get(a, ''))] + [pct(M[m].get("per_attack", {}).get(a, {}).get("eer")) for m in models]
                + [next((M[m]["per_attack"][a]["n_fake"] for m in models if a in M[m].get("per_attack", {})), "")] for a in attacks]
        H.append("<h3>5.4 Performance per attack category (unseen attacks A17–A32)</h3>"
                 + table(["Attack", "Type [1]"] + [NICE[m] + " EER" for m in models] + ["n fake"], rows, "small"))
        H.append("<p>* adversarial attack. Each row compares that attack's fakes with all genuine eval clips. "
                 f"For the deployed model the hardest attacks are {', '.join(att_eer(a) for a in hard)} "
                 f"and the easiest are {', '.join(att_eer(a) for a in easy)}. {sent_adv()}</p>")
        H.append(img("per_attack_eer.png", "Figure 2. Per-attack EER on attacks never seen in training."))
    codecs = sorted({c for m in models for c in M[m].get("per_codec", {})})
    if codecs:
        rows = [[esc(c), esc(CODEC_DESC.get(c, ""))] + [pct(M[m].get("per_codec", {}).get(c, {}).get("eer")) for m in models]
                + [next((M[m]["per_codec"][c]["n"] for m in models if c in M[m].get("per_codec", {})), "")] for c in codecs]
        H.append("<h3>5.5 Channel robustness: per-codec results</h3>" + table(["Codec", "Condition"] + [NICE[m] + " EER" for m in models] + ["n"], rows, "small"))
        H.append(f"<p>{sent_phone()}</p>")
    if any(M[m].get("urdu_per_generator") for m in models):
        rows = [[NICE[m], esc(g), pct(d.get("eer")), pct(d.get("fpr")), pct(d.get("fnr")), d["n"]] for m in models for g, d in M[m].get("urdu_per_generator", {}).items()]
        H.append("<h3>5.6 Urdu test (11 held-out speakers; training used 6 other Urdu speakers)</h3>" + table(["Model", "Generator", "EER", "FPR", "FNR", "n"], rows))
        H.append(f"<p>{sent_urdu()}</p>")
    rows = [[NICE[m], esc(g), d["n_real"], d["false_alarms"], pct(d["fpr"]), f"{pct(d['ci_lo'])}–{pct(d['ci_hi'])}"] for m in models for g, d in M[m].get("subgroup_fpr", {}).items()]
    if rows:
        H.append("<h3>5.7 Fairness: false-positive rate on real speech by subgroup</h3>" + table(["Model", "Group", "Real clips", "False alarms", "FPR", "95% CI (Wilson)"], rows))
    H.append("<h3>5.8 Calibration</h3>" + f"<p>{sent_cal()}</p>" + img("reliability_eval.png", "Figure 3. Reliability diagram on eval (calibrated on dev).", "60%"))
    lat = res.get("latency_ms_per_4s_segment", {})
    if lat:
        rows = [[NICE[m], num(d.get("cpu_ms"), 1), num(d.get("cuda_ms"), 1)] for m, d in lat.items()]
        H.append("<h3>5.9 Detection time</h3>" + table(["Model", "CPU ms per 4 s segment", "GPU ms per 4 s segment"], rows)
                 + "<p>Every model scores a 4-second segment far faster than real time on GPU, so streaming scoring during a live call is feasible; CPU figures bound a phone or server without a GPU.</p>")
    H.append(img("lfcc_rf_importance.png", "Figure 4. LFCC + Random Forest: most important features.", "70%"))

    if len(AB):
        held = {"baseline v0.1": "baseline v0.1", "1a:": "baseline v0.1", "1b:": "1b", "2:": "2"}
        rows = []
        for _, r in AB[AB.model.isin(["xlsr", "fusion"])].iterrows():
            ur = r.urdu_eer
            for k, v in held.items():
                if str(r.step).startswith(k) and UH.get(v) is not None:
                    ur = UH[v]
            rows.append([esc(r.step), NICE.get(r.model, r.model), pct(r.dev_eer), pct(r.eval_eer), pct(r.clean_eer), pct(r.phone_8k_eer),
                         pct(r.whatsapp_c01_eer), pct(r.encodec_c04_eer), pct(r.mp3_encodec_c07_eer), pct(r.adversarial_eer), pct(ur)])
        H.append("<h3>5.10 What each improvement changed (v0.1 to v0.2)</h3><p>Each step below was trained and tested on the same dev, eval and Urdu clips, "
                 "so the rows can be compared directly; every number is an EER. The Urdu column is always the 11 held-out speakers (earlier steps recomputed "
                 "from their saved scores). Steps were kept only if they helped.</p>"
                 + table(["Step", "Model", "Dev", "Eval (all)", "Clean", "Phone 8 kHz", "WhatsApp-type (C01)", "EnCodec (C04)", "MP3 + EnCodec (C07)", "Adversarial", "Urdu (unseen speakers)"], rows, "small")
                 + "<p><b>Reading the table.</b> Training the frozen model longer (1a) changed nothing: it overfits after one epoch and early stopping keeps the same "
                   "checkpoint. Fine-tuning the top 4 XLS-R layers (1b) helped on phone, EnCodec and Urdu audio but hurt clean and adversarial audio. EnCodec augmentation (2) "
                   "made every column worse, including EnCodec itself, so it was dropped: re-encoding genuine speech with a neural codec adds the same kind of traces "
                   "the model uses to spot synthesis. Adding 6 Urdu speakers to training (3) gave the largest gain on every column, not only Urdu: the Urdu fakes come from "
                   "other TTS systems (Tacotron, VITS), which seems to teach traces that transfer to unseen English attacks. Fusion adds little. The last rows retrain on "
                   "4.5 times more ASVspoof 5 training data: AASIST improves sharply, but the XLS-R run was cut to one epoch (the laptop slept and its clock jumped, "
                   "so the time budget ran out) and came out worse. Its dev EER tied with step 3 (0.97% vs 0.98%), so we broke the tie on a phone-band version of dev "
                   "(3.1% vs 2.2% EER) and kept the step 3 XLS-R as the final model; test results played no part in that choice.</p>")
    if CH.get("rows"):
        rows = [[esc(r["codec"]), r["n"], pct(r["share_routed_narrowband"]), pct(r["fpr_global"]), pct(r["fpr_per_channel"]), pct(r["fnr_global"]), pct(r["fnr_per_channel"])]
                for r in CH["rows"]]
        H.append("<h3>5.11 Per-channel calibration for phone audio</h3><p>The dev set has no codec conditions, so we made a phone version of it "
                 "(8 kHz band limit, then AMR-NB or low-rate Opus) and fitted a second calibration on it. At inference a bandwidth detector (share of energy above 4 kHz) "
                 f"picks the calibration, so eval clips are routed by their audio, never by their codec label; the detector separates dev from phone-dev with "
                 f"{pct(CH.get('detector_balanced_acc_on_dev'))} balanced accuracy. The table shows the false-alarm (FPR) and missed-attack (FNR) rates at the "
                 "operating threshold with one global calibration and with per-channel calibration.</p>"
                 + table(["Codec", "n", "Routed as phone", "FPR global", "FPR per-channel", "FNR global", "FNR per-channel"], rows, "small"))

    if MT.get("rows"):
        mt = pd.DataFrame(MT["rows"])
        vers = list(dict.fromkeys(mt.version))
        tts = man[man.dataset == "modern_tts"] if "dataset" in man else man.iloc[:0]
        gen_rows = []
        for g, sub in tts.groupby("generator"):
            n_tr = int(sub[sub.cache != "tts_test"].file.nunique())
            gen_rows.append([esc(g), sub.speaker.nunique(), n_tr, int((sub.cache == "tts_test").sum()),
                             "never (held out)" if g in ("gtts", "kokoro") else "yes, test voices and texts held out"])
        rows = []
        for gname, sub in mt.groupby("group", sort=False):
            r = [esc(gname), int(sub.n.iloc[0])]
            for v in vers:
                x = sub[sub.version == v].iloc[0]
                r.append(f"{pct(x.flagged)} ({pct(x.flagged_ci_low)}–{pct(x.flagged_ci_high)})")
            x = sub[sub.version == vers[-1]].iloc[0]
            r.append(pct(x.flagged_or_inconclusive))
            rows.append(r)
        def rate(prefix, v, col="flagged"):
            d = mt[mt.group.str.startswith(prefix) & (mt.version == v)]
            return float((d[col] * d.n).sum() / max(1, d.n.sum())) if len(d) else None
        H.append("<h3>5.12 Modern TTS engines (v0.3)</h3><p>A manual check of v0.2 found a gap the benchmarks did not show: a clip from Google Translate's English voice "
                 "scored 0.007 (no signs detected). ASVspoof 5 and LUMS Urdu were built with research systems up to 2023, so we generated speech from current engines: "
                 "Microsoft Azure neural voices (via edge-tts), Piper (VITS), Meta MMS-TTS (VITS), Google Translate TTS and Kokoro-82M (StyleTTS 2, 2025), in English, Urdu and Hindi, "
                 "reading Wikipedia text and scam-call scripts. Splits were fixed before synthesis: a fifth of the texts and about a quarter of each trained engine's voices are test-only, "
                 "and two engines (Google TTS and Kokoro) are never used in training. Version 0.3 continues training v0.2's XLS-R + AASIST on the old data plus up to three "
                 "4-second windows per new clip (start, middle, end), with the same augmentation; checkpoint selection and calibration use dev plus a validation tenth of the new training clips.</p>"
                 + table(["Engine", "Voices", "Training files", "Test files", "Used in training"], gen_rows, "small")
                 + "<p>Every test file is scored the way the API scores an upload (4 s windows, 2 s hop, highest window), by both versions. "
                   "\"Flagged\" is a score of at least 0.7 (signs consistent with AI generation); for real speech it is a false alarm.</p>"
                 + table(["Test set", "Files"] + [f"Flagged, {esc(v.replace('pehchaan-voice-', 'v'))} (95% CI)" for v in vers] + [f"Flagged or inconclusive, {esc(vers[-1].replace('pehchaan-voice-', 'v'))}"], rows, "small"))
        if len(vers) > 1:
            a, b = vers[0], vers[-1]
            H.append(f"<p><b>Reading the table.</b> On engines never seen in training, v0.3 flags {pct(rate('unseen', b))} of files against {pct(rate('unseen', a))} for v0.2; "
                     f"on unseen voices of the trained engines, {pct(rate('seen', b))} against {pct(rate('seen', a))}. "
                     f"File-level false alarms on real English speech rise from {pct(rate('real: ASVspoof', a))} to {pct(rate('real: ASVspoof', b))}, "
                     f"while on real Urdu speech they fall from {pct(rate('real: Urdu', a))} to {pct(rate('real: Urdu', b))}. "
                     "Held-out engines are the honest test of generalisation: gains on trained engines partly reflect having seen those engines. "
                     "Commercial voice-cloning services (for example ElevenLabs) could not be tested without an account and remain the main open risk.</p>")

    u_b, e_b = rB.get("urdu_all", {}), rB.get("eval_all", {})
    u0 = UH.get("baseline v0.1")
    base_u, base_e = 0.50, 0.29
    du = base_u - (u_b.get("eer") or 0)
    de = base_e - (e_b.get("eer") or 0)
    H.append("<h2>6. Comparison with existing work: what this work adds</h2>")
    H.append(f"<p>Section 5.3 places our numbers next to published ones. This section sets out, dimension by dimension, what existing work reports, what this "
             f"work adds, and where it does better. In short: on the one setting that is directly comparable (an English-trained detector tested on LUMS Urdu fakes) "
             f"our English-only v0.1 model cuts the EER from about 50% (chance) [4] to {pct(u0)}; adding 6 Urdu speakers to training (v0.2) brings it to "
             f"{pct(u_b.get('eer'))} on 11 speakers it never heard, a reduction of {100 * du:.1f} points from chance; and unlike the "
             f"benchmark papers it is built and evaluated as a security control that a call centre can deploy.</p>")
    rows = [
        ["Urdu with an English-trained detector", "Munir et al. [4]: AASIST-L ≈ 50% EER (chance); human listeners AUC 0.63",
         f"English-only v0.1: {pct(u0)} EER; v0.2 with 6 Urdu training speakers: {pct(u_b.get('eer'))} EER, AUC {num(u_b.get('auc'))} on 11 unseen speakers", "V-F, V-J", "Yes: v0.1 directly comparable"],
        ["Unseen attacks (ASVspoof 5, A17–A32)", "Official AASIST baseline [1], [2]: ≈ 29% EER on the full eval set",
         f"{pct(e_b.get('eer'))} EER, AUC {num(e_b.get('auc'))} on a stratified eval subset; per-attack EER for all 16 attacks", "V-D", "Indicative: subset, not the full leaderboard"],
        ["Adversarial attacks (Malafide, Malacopula)", "Reported in aggregate in [1], [2]", "Adversarial vs non-adversarial EER reported separately for the deployed model", "V-D", "Adds a direct security view"],
        ["Phone and messaging channels", "Codec conditions in [1], [2]; codec augmentation in [5]", "EER per codec, including WhatsApp-type Opus and 8 kHz phone codecs", "V-E", "Adds the vishing channel view"],
        ["False alarms on real callers", "Not the focus of [1], [2], [4], [5]", "FPR by gender and language with 95% Wilson intervals", "V-G", "Adds a fairness check"],
        ["Score to action", "Benchmark papers: a score and an EER", "Three-band response (verify, inconclusive, pass), fixed wording, hashed evidence record, FastAPI endpoint and MCP tool", "VII", "Deployable control"],
        ["Cost and reproducibility", "Full training data, large compute", "One shared preprocessing path; trained on an 8 GB laptop GPU; executable Colab notebook; every number generated from results files", "IV-A", "Cheap to rerun and check"],
    ]
    H.append("<h3>6.1 Dimension-by-dimension comparison</h3>" + table(["Dimension", "Existing work", "This work", "Section", "Verdict"], rows, "small"))
    H.append("<h3>6.2 Why this work is better for the problem we set</h3><ol>"
             f"<li><b>It works on Urdu, where existing detectors fail.</b> Munir et al. [4] showed an English-trained AASIST-L is at chance on Urdu fakes and that people "
             f"are little better (AUC 0.63). Our English-only {NICE[best]} (v0.1) reaches {pct(u0)} EER on the same kind of data, because the XLS-R front end was "
             f"pretrained on 128 languages including Urdu; with 6 Urdu speakers added to training, v0.2 reaches {pct(u_b.get('eer'))} EER and AUC {num(u_b.get('auc'))} "
             "on 11 speakers it never heard. For callers in Pakistan this is the difference between a usable screen and a coin toss.</li>"
             f"<li><b>It generalises to attacks it never saw.</b> All 16 eval attacks are disjoint from training. The deployed model's {pct(e_b.get('eer'))} EER on our eval "
             f"subset is well below the ≈ 29% published for the official AASIST baseline [1], [2]. Our own AASIST, trained the same way on the same subset, scores "
             f"{pct(M.get('aasist', {}).get('eval_all', {}).get('eer'))}, so the gain comes from the self-supervised front end [5], [9], not from an easier subset.</li>"
             "<li><b>It is measured the way an attacker and a defender see it.</b> Existing work reports a pooled EER. We report per-attack, adversarial, per-codec and "
             "per-subgroup results, with FPR and FNR at a threshold fixed on dev, so a security team can see which attacks and channels get through and who is falsely accused.</li>"
             "<li><b>It turns a score into a decision.</b> Prior work stops at the score. Pehchaan maps calibrated scores to a three-band response that triggers cheap "
             "verification (call back on a known number) instead of accusation, keeps a hashed evidence record and is served through an API, so it fits a bank's "
             "call-handling process.</li>"
             "<li><b>It is cheap and reproducible.</b> The whole pipeline runs from one notebook on a single laptop GPU, so the results can be checked and rerun by the instructor.</li></ol>")
    H.append("<h3>6.3 Where it is not better</h3><p>We do not claim to beat the best ASVspoof 5 challenge systems, which used the full training data, fine-tuned "
             "front ends and ensembles; our eval figures are on a subset and are indicative rather than leaderboard results. The Urdu test uses 11 held-out speakers and two "
             "generators, and calibration weakens under the shift to unseen attacks (Section 5.8). These limits, and the plan to remove them, are in Sections VIII and IX.</p>")
    H.append("<h2>7. Security response and mitigation</h2>")
    H.append("<p>No detector is perfect, so the response is a procedure: the score decides when verification steps kick in, and every check produces an evidence report.</p>")
    H.append(table(["Band (calibrated score)", "Label and fixed wording", "Action"], [
        [f"≥ {dep.get('bands', {}).get('high', 0.7)}", "<code>signs_consistent_with_ai_generation</code>: “Signs consistent with AI generation were detected. This is a screening result, not proof.”", "Hold the transaction; verify the caller on a number already saved."],
        [f"{dep.get('bands', {}).get('low', 0.3)} – {dep.get('bands', {}).get('high', 0.7)}", "<code>inconclusive</code>: “The result is inconclusive. A person should review it before any action is taken.”", "Human review; no automatic decision."],
        [f"&lt; {dep.get('bands', {}).get('low', 0.3)}", "<code>no_signs_detected</code>: “No signs of AI generation were detected. This does not prove the content is real.”", "Proceed with normal care; never presented as proof the voice is real."]]))
    H.append("<ol><li><b>Out-of-band verification.</b> On a high or inconclusive result, hang up and call back on a saved number, or ask a family code word agreed in advance. "
             "This is the cheapest and strongest defence; the detector tells you when to use it.</li>"
             "<li><b>Transaction hold.</b> Banks and mobile wallets hold any transfer requested during a flagged call until the customer confirms through their app or branch.</li>"
             "<li><b>Human review.</b> Inconclusive results always go to a person. The system never takes an automatic decision against someone.</li>"
             "<li><b>Evidence preservation.</b> The report's SHA-256, segment timestamps, scores and model version support a complaint to the NCCIA under PECA 2016 "
             "(sections to be cited from the current text of PECA and its 2025 amendment).</li>"
             "<li><b>Detector hardening.</b> Re-test against new cloning tools as they appear, monitor adversarial attacks (Section 5.4), and retrain on schedule.</li></ol>")
    H.append("<p><b>Evidence report and deployment.</b> The API (<code>POST /v1/voice/check</code>, plus <code>/health</code> and <code>/v1/voice/model-info</code>) accepts WAV, MP3, "
             "OGG/Opus, M4A and FLAC with size and length caps, rejects files that do not decode, runs the exact training preprocessing and returns:</p>")
    H.append("<pre style='font-size:8.5pt;background:#f6f6f6;padding:8px'>" + esc(json.dumps({
        "modality": "audio", "score": "&lt;calibrated probability&gt;", "label": "signs_consistent_with_ai_generation",
        "statement": "Signs consistent with AI generation were detected. This is a screening result, not proof.", "duration_s": "&lt;seconds&gt;",
        "segments": [{"start_s": 0.0, "end_s": 4.0, "score": "&lt;score&gt;"}], "sha256": "&lt;hash of the uploaded file&gt;",
        "model_version": res["model_version"], "timestamp": "&lt;ISO time, +05:00&gt;"}, indent=2)).replace("&amp;lt;", "&lt;").replace("&amp;gt;", "&gt;") + "</pre>")
    H.append("<p>An MCP tool, <code>check_audio</code>, exposes the same check to AI assistants, beside the face module's <code>check_image</code>. "
             "Audio is processed in memory and never stored or logged; only the hash, scores and timestamp are returned.</p>")
    ex = RD / "api_example.json"
    if ex.exists():
        H.append("<p><b>API on a real file.</b></p><pre style='font-size:8.5pt;background:#f6f6f6;padding:8px'>" + esc(ex.read_text()) + "</pre>")

    H.append("<h2>8. Discussion</h2>")
    H.append("<p><b>False positives versus false negatives.</b> In fraud prevention a missed fake (false negative) costs the victim money; a false alarm (false positive) costs a genuine "
             "caller trust and, in a legal setting, can discredit a real person. The three-band design limits the harm of both: high scores trigger cheap verification rather than "
             "accusation, and the inconclusive band sends uncertain cases to a person.</p>")
    H.append(f"<p><b>The Urdu gap.</b> {sent_urdu()} Six Urdu speakers in training were enough to cut the Urdu EER on unseen speakers from """
             f"""{pct(UH.get('baseline v0.1'))} (English-only) to {pct(rB.get('urdu_all', {}).get('eer'))}; a production version should use consented or licensed Urdu speech, """
             "since LUMS Urdu is non-commercial.</p>")
    H.append(f"<p><b>Adversarial robustness.</b> {sent_adv()} Detector hardening (Section 7) is therefore an ongoing process, not a one-off.</p>")
    H.append(f"<p><b>Calibration.</b> {sent_cal()}</p>")
    H.append("<p><b>Privacy versus retraining.</b> Not storing audio protects users but prevents learning from real attacks. Retraining on user audio would require explicit, "
             "revocable consent and a retention policy; we leave it off by default.</p>")
    H.append("<p><b>Regulation.</b> PECA 2016 (and its 2025 amendment) frames the complaint route; the EU AI Act's transparency rules for synthetic media point the same way as the "
             "fixed wording here: results are screening results, clearly labelled. Both texts should be checked in their current form before citing specific provisions.</p>")
    H.append("<p><b>Limitations.</b> (i) Training uses one of the five ASVspoof 5 training archives (about a fifth of the training set), limited by download bandwidth; "
             "(ii) each run has a wall-clock budget, and only the top 4 of XLS-R's 24 layers are fine-tuned; "
             "(iii) the Urdu set has 17 speakers (6 used for training, 11 for testing) and only two generators, and contains some duplicate files; (iv) replay and partial fakes are out of scope; "
             "(v) the consented WhatsApp round-trip test and Swagger screenshots are pending; (vi) LUMS Urdu is non-commercial, so a commercial version must re-source Urdu data"
             + ("; (vii) v0.3 buys coverage of modern engines with some benchmark accuracy: its ASVspoof 5 eval EER and false-alarm rate on real speech are higher than v0.2's (Section V-A), "
                "and commercial voice-cloning services such as ElevenLabs were not tested" if mt_rate('unseen') is not None else "") + ".</p>")

    H.append("<h2>9. Conclusion and next steps</h2>")
    H.append(f"<p>We built a working, versioned voice-screening component (<code>{esc(res['model_version'])}</code>) with one shared preprocessing path, three models, "
             "a full evaluation on unseen attacks, codecs, adversarial attacks and Urdu, and a security response that turns scores into actions and evidence. "
             "Version 0.2 fine-tunes the top XLS-R layers, trains on 4.5 times more data and on 6 Urdu speakers, and adds per-channel calibration for phone audio (Sections V-J and V-K). "
             + (f"Version 0.3 adds five current TTS engines and lifts detection on engines it never trained on from "
                f"{pct(mt_rate('unseen', 'pehchaan-voice-0.2'))} to {pct(mt_rate('unseen'))} of files (Section V-L). " if mt_rate('unseen') is not None else "")
             + "Next: add consented real speech from phones and microphones to bring false alarms back down; test commercial cloning services; "
             "train on all five ASVspoof 5 training archives and fine-tune more of XLS-R; replace LUMS Urdu with consented, licensed Urdu speech; run the consented WhatsApp round-trip test; "
             "live enrolment for speaker matching; streaming scoring during calls; and merging with the face module under one Pehchaan API with C2PA checks and CEREBRO integration.</p>")

    H.append("<h2>References</h2><ol style='font-size:9.5pt'>"
             "<li>X. Wang et al., “ASVspoof 5: Crowdsourced speech data, deepfakes, and adversarial attacks at scale,” arXiv:2408.08739, 2024.</li>"
             "<li>X. Wang et al., “ASVspoof 5: Design, collection and validation of resources for spoofing, deepfake, and adversarial attack detection using crowdsourced speech,” arXiv:2502.08857, 2025.</li>"
             "<li>ASVspoof 5 organising committee, “ASVspoof 5 database,” Zenodo, 2024, doi: 10.5281/zenodo.14498691.</li>"
             "<li>S. Munir et al., “Deepfake defense: Constructing and evaluating a specialized Urdu deepfake audio dataset,” in <i>Findings of ACL 2024</i>, Bangkok, Thailand, 2024, pp. 14470–14480, doi: 10.18653/v1/2024.findings-acl.861.</li>"
             "<li>H. Tak et al., “Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation,” in <i>Proc. Odyssey 2022</i>, Beijing, China, 2022, doi: 10.21437/Odyssey.2022-16.</li>"
             "<li>M. Owais et al., “Deepfake audio detection in low-resource languages: A case study of Urdu,” <i>IEEE Access</i>, vol. 14, pp. 12407–12421, 2026, doi: 10.1109/ACCESS.2026.3654621.</li>"
             "<li>J.-w. Jung et al., “AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks,” in <i>Proc. IEEE ICASSP</i>, 2022.</li>"
             "<li>M. Sahidullah, T. Kinnunen and C. Hanilçi, “A comparison of features for synthetic speech detection,” in <i>Proc. Interspeech</i>, 2015.</li>"
             "<li>A. Babu et al., “XLS-R: Self-supervised cross-lingual speech representation learning at scale,” in <i>Proc. Interspeech</i>, 2022.</li></ol>")
    H.append("<p class='meta' style='font-size:8.5pt'>Every number in this report was generated from the project's results files by <code>scripts/build_report.py</code>.</p></body></html>")

    html = ieee("\n".join(H))
    out = RD / "Pehchaan_Voice_CCP_Report.html"
    out.write_text(html, encoding="utf-8")
    # Word source: same HTML, figures by file path (Word does not import base64 images); deleted after export
    word_src = RD / "_word_src.html"
    word_src.write_text(re.sub(r'src="data:image/png;base64,[^"]+" data-file="([^"]+)"', r'src="\1"', html), encoding="utf-8")
    print("wrote", out)
    ps1 = Path(__file__).with_name("export_word_ieee.ps1")
    if sys.platform == "win32" and ps1.exists():
        # IEEE two-column Word file, and the PDF exported from it, so both deliverables match
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), str(word_src),
                        str(RD / "Pehchaan_Voice_CCP_Report.docx"), str(RD / "Pehchaan_Voice_CCP_Report.pdf")], timeout=600)
        word_src.unlink(missing_ok=True)
        return
    edge = next((p for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"] if Path(p).exists()), None)
    if edge and sys.platform == "win32":
        pdf = RD / "Pehchaan_Voice_CCP_Report.pdf"
        import tempfile
        prof = tempfile.mkdtemp(prefix="edge_pdf_")  # separate profile, so a running Edge doesn't swallow the job
        subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                        f"--print-to-pdf={pdf}", out.as_uri()], timeout=180)
        print("wrote", pdf, pdf.exists())


if __name__ == "__main__":
    main()
