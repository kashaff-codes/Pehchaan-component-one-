"""Modern TTS set (v0.3): synthetic speech from current engines, to cover generators ASVspoof 5 and LUMS lack.

Writes <data_root>/raw/modern_tts/<engine>/<voice>/<id>.<ext> and an index, modern_tts/index.csv
(engine, voice, lang, text_id, split, rel = path under modern_tts/). Splits are fixed before synthesis:
  * texts: 80 % train / 20 % test (hash of the text), so no test sentence is ever trained on;
  * voices: within a trained engine, about a quarter of the voices are test-only;
  * held-out engines (HELD_OUT) are test-only: they measure generators the model has never seen.

    python scripts/make_modern_tts.py texts                 # fetch and chunk the text pool
    python scripts/make_modern_tts.py edge --per-voice 50   # Microsoft neural voices (network)
    python scripts/make_modern_tts.py piper --per-voice 40  # Piper / VITS voices (local, CPU)
    python scripts/make_modern_tts.py mms --n 300           # Meta MMS-TTS (VITS; GPU if present)
    python scripts/make_modern_tts.py gtts --per-voice 30   # Google Translate TTS (held out)
    python scripts/make_modern_tts.py kokoro                # Kokoro-82M, StyleTTS 2 family, 2025 (held out)
    python scripts/make_modern_tts.py index                 # rebuild index.csv from the files
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pehchaan.voice import config  # noqa: E402

HELD_OUT = {"gtts", "kokoro", "xtts"}          # engines never used for training
UA = {"User-Agent": "pehchaan-research-dataset/0.3 (academic project)"}


def root() -> Path:
    d = Path(config.load().paths.data_root) / "raw" / "modern_tts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


def text_split(t: str) -> str:
    return "test" if h("text:" + t) % 5 == 0 else "train"


def voice_split(engine: str, voice: str) -> str:
    if engine in HELD_OUT:
        return "test"
    return "test" if h(f"voice:{engine}:{voice}") % 4 == 0 else "train"


# --------------------------------------------------------------------------- text pool
SCAM_EN = [
    "Hello, this is {org} calling about a suspicious transaction of {amt} on your account. Please confirm the code we just sent you.",
    "Hi {rel}, it's me. I've lost my phone and I'm using a friend's. Can you send {amt} to this number? I'll explain later.",
    "This is officer {name} from the {org}. There is a case registered against your national identity card number.",
    "Your parcel could not be delivered. Press one to speak to an agent and confirm your address and card details.",
    "Good afternoon, I am calling from {org} customer support. Your account will be blocked today unless you verify it.",
    "{rel}, please don't tell anyone, I'm in trouble and I need {amt} urgently. I'll pay you back next week.",
    "Congratulations, you have won {amt} in our lucky draw. To claim it we only need a small processing fee.",
    "Hi, it's {name} from the office. The director needs those gift cards before the meeting, can you buy them now?",
]
SCAM_UR = [
    "السلام علیکم، میں {org} سے بات کر رہا ہوں۔ آپ کے اکاؤنٹ سے {amt} کی مشکوک ٹرانزیکشن ہوئی ہے، براہ کرم کوڈ بتائیں۔",
    "{rel}، میں بول رہا ہوں، میرا فون گم ہو گیا ہے۔ جلدی سے اس نمبر پر {amt} بھیج دیں، میں بعد میں بتاتا ہوں۔",
    "میں {org} سے انسپکٹر {name} بات کر رہا ہوں۔ آپ کے شناختی کارڈ نمبر پر ایک مقدمہ درج ہوا ہے۔",
    "مبارک ہو، آپ نے انعامی اسکیم میں {amt} جیتے ہیں۔ رقم وصول کرنے کے لیے صرف تھوڑی سی فیس ادا کریں۔",
    "آپ کا اکاؤنٹ آج بند کر دیا جائے گا، جب تک آپ اپنی معلومات کی تصدیق نہیں کرتے۔",
    "{rel}، کسی کو مت بتانا، میں مصیبت میں ہوں اور مجھے فوراً {amt} چاہییں۔",
]
FILL = {
    "org": ["your bank", "the State Bank", "the FIA cyber crime wing", "Easypaisa", "JazzCash", "HBL", "the courier company", "the tax office"],
    "amt": ["fifty thousand rupees", "twenty five thousand rupees", "two hundred dollars", "one lakh rupees", "five thousand rupees"],
    "rel": ["Mum", "Dad", "Ammi", "Abbu", "bhai", "aunty"],
    "name": ["Ahmed", "Khan", "Sarah", "Bilal", "Ayesha", "Raza"],
}
FILL_UR = {
    "org": ["آپ کے بینک", "اسٹیٹ بینک", "ایف آئی اے سائبر کرائم", "ایزی پیسہ", "جاز کیش"],
    "amt": ["پچاس ہزار روپے", "پچیس ہزار روپے", "ایک لاکھ روپے", "پانچ ہزار روپے"],
    "rel": ["امی", "ابو", "بھائی", "خالہ"],
    "name": ["احمد", "خان", "بلال", "رضا"],
}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def _wiki(lang: str, calls: int) -> list[str]:
    out = []
    for _ in range(calls):
        url = (f"https://{lang}.wikipedia.org/w/api.php?action=query&generator=random&grnnamespace=0&grnlimit=20"
               "&prop=extracts&exintro=1&explaintext=1&exlimit=20&format=json")
        try:
            j = json.loads(_get(url))
        except Exception as e:  # network hiccup: keep what we have
            print("wiki", lang, e); continue
        out += [p.get("extract", "") for p in j.get("query", {}).get("pages", {}).values()]
    return out


def _chunks(text: str, lo: int, hi: int) -> list[str]:
    """Sentences grouped into chunks of lo..hi words (about 4 to 12 s of speech)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?۔।])\s+", re.sub(r"\s+", " ", text)) if s.strip()]
    out, cur = [], []
    for s in sents:
        cur.append(s)
        n = sum(len(c.split()) for c in cur)
        if n >= lo:
            if n <= hi:
                out.append(" ".join(cur))
            cur = []
    return out


def cmd_texts(a):
    rng = random.Random(0)
    pool = {"en": [], "ur": [], "hi": []}
    for lang, calls in (("en", 40), ("ur", 40), ("hi", 25)):
        for t in _wiki(lang, calls):
            pool[lang] += _chunks(t, 12, 35)
    # public-domain prose (Project Gutenberg): older register, long sentences
    for gid in (1342, 1661, 84):
        try:
            t = _get(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt").decode("utf-8", "ignore")
            body = t[t.find("*** START"):t.find("*** END")]
            ch = _chunks(body, 12, 35)
            pool["en"] += rng.sample(ch, min(400, len(ch)))
        except Exception as e:
            print("gutenberg", gid, e)
    for _ in range(400):
        pool["en"].append(rng.choice(SCAM_EN).format(**{k: rng.choice(v) for k, v in FILL.items()}))
    for _ in range(300):
        pool["ur"].append(rng.choice(SCAM_UR).format(**{k: rng.choice(v) for k, v in FILL_UR.items()}))
    rows = []
    for lang, ts in pool.items():
        for t in dict.fromkeys(ts):  # dedupe, keep order
            if 4 <= len(t.split()) <= 45 and not re.search(r"[{}<>=|\[\]]", t):
                rows.append({"text_id": f"{lang}_{h(t):08x}", "lang": lang, "split": text_split(t), "text": t})
    (root() / "texts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    for lang in pool:
        r = [x for x in rows if x["lang"] == lang]
        print(lang, len(r), "texts,", sum(x["split"] == "test" for x in r), "test")


def texts_for(lang: str, split: str, n: int, seed: str) -> list[dict]:
    rows = [r for r in json.loads((root() / "texts.json").read_text(encoding="utf-8")) if r["lang"] == lang and r["split"] == split]
    random.Random(h(seed)).shuffle(rows)
    return rows[:n]


def plan(engine: str, voice: str, lang: str, n: int) -> list[tuple[dict, Path]]:
    """Texts this voice should speak (its own split), skipping files that already exist."""
    sp = voice_split(engine, voice)
    d = root() / engine / re.sub(r"[^\w.-]", "_", voice)
    d.mkdir(parents=True, exist_ok=True)
    return [(t, d / t["text_id"]) for t in texts_for(lang, sp, n, f"{engine}:{voice}")]


# --------------------------------------------------------------------------- engines
def cmd_edge(a):
    import edge_tts

    async def run():
        voices = await edge_tts.list_voices()
        vs = [(v["ShortName"], v["Locale"][:2]) for v in voices
              if v["Locale"].startswith(("en-", "ur-", "hi-")) and "Multilingual" not in v["ShortName"]]
        print(len(vs), "voices")
        sem = asyncio.Semaphore(a.workers)

        async def one(voice, t, p):
            out = p.with_suffix(".mp3")
            if out.exists():
                return
            async with sem:
                for k in range(3):
                    try:
                        await edge_tts.Communicate(t["text"], voice, rate=random.choice(["-10%", "+0%", "+0%", "+10%"])).save(str(out))
                        return
                    except Exception as e:
                        if k == 2:
                            print("edge fail", voice, e)
                        await asyncio.sleep(2 + 3 * k)

        jobs = [one(v, t, p) for v, lang in vs for t, p in plan("edge", v, lang, a.per_voice)]
        for i in range(0, len(jobs), 200):
            await asyncio.gather(*jobs[i:i + 200]); print("edge", min(i + 200, len(jobs)), "/", len(jobs))
    asyncio.run(run())


PIPER_VOICES = [
    "en_US-lessac-medium", "en_US-amy-medium", "en_US-ryan-high", "en_US-joe-medium", "en_US-kristin-medium",
    "en_US-kathleen-low", "en_US-hfc_female-medium", "en_US-hfc_male-medium", "en_US-john-medium", "en_US-norman-medium",
    "en_US-bryce-medium", "en_US-danny-low", "en_US-kusal-medium", "en_US-l2arctic-medium", "en_US-arctic-medium",
    "en_US-libritts_r-medium", "en_GB-alan-medium", "en_GB-alba-medium", "en_GB-cori-high", "en_GB-jenny_dioco-medium",
    "en_GB-northern_english_male-medium", "en_GB-semaine-medium", "en_GB-southern_english_female-low", "en_GB-vctk-medium",
    "hi_IN-pratham-medium", "hi_IN-priyamvada-medium",
]


def cmd_piper(a):
    import wave
    from piper import PiperVoice, SynthesisConfig
    vdir = root() / "_piper_voices"
    vdir.mkdir(exist_ok=True)
    import subprocess
    for name in PIPER_VOICES:
        onnx = vdir / f"{name}.onnx"
        if not onnx.exists():
            r = subprocess.run([sys.executable, "-m", "piper.download_voices", "--download-dir", str(vdir), name], capture_output=True, text=True)
            if not onnx.exists():
                print("skip", name, r.stderr[-200:]); continue
        pv = PiperVoice.load(str(onnx))
        n_spk = int(pv.config.num_speakers or 1)
        lang = name[:2]
        todo = plan("piper", name, lang, a.per_voice)
        rng = random.Random(h(name))
        for t, p in todo:
            out = p.with_suffix(".wav")
            if out.exists():
                continue
            sc = SynthesisConfig(speaker_id=rng.randrange(n_spk) if n_spk > 1 else None,
                                 length_scale=rng.uniform(0.9, 1.15), noise_scale=rng.uniform(0.5, 0.8))
            with wave.open(str(out), "wb") as w:
                pv.synthesize_wav(t["text"], w, syn_config=sc)
        print("piper", name, len(todo))


MMS = {"mms-eng": ("facebook/mms-tts-eng", "en"), "mms-hin": ("facebook/mms-tts-hin", "hi"),
       "mms-urd": ("facebook/mms-tts-urd-script_arabic", "ur")}


def cmd_mms(a):
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer, VitsModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for voice, (hf, lang) in MMS.items():
        tok = AutoTokenizer.from_pretrained(hf)
        m = VitsModel.from_pretrained(hf).to(dev).eval()
        todo = plan("mms", voice, lang, a.n)
        torch.manual_seed(h(voice))
        for t, p in todo:
            out = p.with_suffix(".wav")
            if out.exists():
                continue
            ids = tok(t["text"], return_tensors="pt").to(dev)
            if ids["input_ids"].shape[1] < 2:
                continue
            m.speaking_rate = float(np.random.uniform(0.9, 1.1))
            with torch.no_grad():
                y = m(**ids).waveform[0].float().cpu().numpy()
            sf.write(out, y, m.config.sampling_rate)
        print("mms", voice, voice_split("mms", voice), len(todo))
        del m; torch.cuda.empty_cache()


GTTS = [("en", "com"), ("en", "co.uk"), ("en", "com.au"), ("en", "co.in"), ("en", "ca"), ("en", "ie"), ("en", "co.za"),
        ("ur", "com"), ("hi", "co.in")]


def cmd_gtts(a):
    import time
    from gtts import gTTS
    for lang, tld in GTTS:
        voice = f"{lang}-{tld}"
        todo = plan("gtts", voice, lang, a.per_voice)
        for t, p in todo:
            out = p.with_suffix(".mp3")
            if out.exists():
                continue
            for k in range(3):
                try:
                    gTTS(t["text"], lang=lang, tld=tld).save(str(out)); break
                except Exception as e:
                    print("gtts retry", voice, e); time.sleep(5 * (k + 1))
            time.sleep(0.3)
        print("gtts", voice, len(todo))


KOKORO = {"a": ["af_heart", "af_bella", "af_nicole", "am_adam", "am_michael", "am_fenrir"],
          "b": ["bf_emma", "bf_isabella", "bm_george", "bm_lewis"], "h": ["hf_alpha", "hm_omega"]}


def cmd_kokoro(a):
    import soundfile as sf
    from kokoro import KPipeline
    for code, voices in KOKORO.items():
        pipe = KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M")
        lang = "hi" if code == "h" else "en"
        for v in voices:
            todo = plan("kokoro", v, lang, a.per_voice)
            rng = random.Random(h(v))
            for t, p in todo:
                out = p.with_suffix(".wav")
                if out.exists():
                    continue
                import numpy as np
                y = np.concatenate([np.asarray(r.audio) for r in pipe(t["text"], voice=v, speed=rng.uniform(0.9, 1.1))])
                sf.write(out, y, 24000)
            print("kokoro", v, len(todo))


def cmd_index(a):
    import pandas as pd
    texts = {r["text_id"]: r for r in json.loads((root() / "texts.json").read_text(encoding="utf-8"))}
    rows = []
    for p in sorted(root().glob("*/*/*")):
        if p.suffix not in (".mp3", ".wav") or p.parts[-3].startswith("_") or p.stat().st_size < 2000:
            continue
        engine, voice, tid = p.parts[-3], p.parts[-2], p.stem
        t = texts.get(tid, {})
        rows.append({"engine": engine, "voice": voice, "lang": t.get("lang", "?"), "text_id": tid,
                     "split": voice_split(engine, voice) if t.get("split") == "train" else "test",
                     "held_out_engine": engine in HELD_OUT, "rel": p.relative_to(root()).as_posix()})
    df = pd.DataFrame(rows)
    df.to_csv(root() / "index.csv", index=False)
    print(df.groupby(["engine", "split"]).size().to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("texts")
    p = sub.add_parser("edge"); p.add_argument("--per-voice", type=int, default=50); p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("piper"); p.add_argument("--per-voice", type=int, default=40)
    p = sub.add_parser("mms"); p.add_argument("--n", type=int, default=300)
    p = sub.add_parser("gtts"); p.add_argument("--per-voice", type=int, default=30)
    p = sub.add_parser("kokoro"); p.add_argument("--per-voice", type=int, default=25)
    sub.add_parser("index")
    a = ap.parse_args()
    {"texts": cmd_texts, "edge": cmd_edge, "piper": cmd_piper, "mms": cmd_mms, "gtts": cmd_gtts, "kokoro": cmd_kokoro, "index": cmd_index}[a.cmd](a)


if __name__ == "__main__":
    main()
