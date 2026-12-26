// Pehchaan voice check: sends one clip to /v1/voice/check and draws the reading.
(() => {
  const $ = (id) => document.getElementById(id);
  const NAMES = {
    no_signs_detected: 'No signs detected',
    inconclusive: 'Inconclusive',
    signs_consistent_with_ai_generation: 'Signs consistent with AI generation',
  };
  let info = { bands: { low: 0.3, high: 0.7 }, actions: {}, accepted: ['.wav', '.mp3', '.ogg', '.opus', '.m4a', '.flac'], max_upload_mb: 25 };
  let clip = null; // { blob, name }
  let last = null;

  // model info
  fetch('/v1/voice/model-info').then((r) => (r.ok ? r.json() : Promise.reject(r))).then((m) => {
    info = { ...info, ...m };
    $('model-chip').textContent = m.model_version;
    $('accepted').textContent = `${m.accepted.map((e) => e.slice(1)).join(', ')}, up to ${m.max_upload_mb} MB and ${Math.round(m.max_duration_s / 60)} minutes`;
    drawBands();
    if (last) $('action').textContent = (info.actions || {})[last.label] || '';
  }).catch(() => { $('model-chip').textContent = 'model not loaded'; });

  function drawBands() {
    const { low, high } = info.bands;
    $('band-no').style.flexBasis = `${low * 100}%`;
    $('band-mid').style.flexBasis = `${(high - low) * 100}%`;
    $('band-yes').style.flexBasis = `${(1 - high) * 100}%`;
  }
  drawBands();

  // choosing a clip
  const help = $('help');
  const say = (msg, bad = false) => { help.textContent = msg; help.classList.toggle('is-bad', bad); };

  function setClip(blob, name) {
    const ext = (name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
    if (!info.accepted.includes(ext)) { say(`A ${ext || 'file without an extension'} cannot be read. Use ${info.accepted.join(', ')}.`, true); return; }
    if (blob.size > info.max_upload_mb * 1024 * 1024) { say(`That file is over ${info.max_upload_mb} MB.`, true); return; }
    clip = { blob, name };
    $('picked-name').textContent = `${name}, ${(blob.size / 1024).toFixed(0)} KB`;
    const player = $('player');
    if (player.src) URL.revokeObjectURL(player.src);
    player.src = URL.createObjectURL(blob);
    $('picked').hidden = false;
    $('check-btn').disabled = false;
    say('');
  }

  $('file').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) setClip(f, f.name); });
  const zone = $('drop-zone');
  ['dragenter', 'dragover'].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add('is-over'); }));
  ['dragleave', 'drop'].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove('is-over'); }));
  zone.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) setClip(f, f.name); });

  // recording: MediaRecorder, then re-encoded to 16 kHz mono WAV so the API accepts it
  let rec = null, chunks = [], t0 = 0, timer = 0;
  const recBtn = $('rec-btn');
  if (!navigator.mediaDevices || !window.MediaRecorder) { recBtn.disabled = true; recBtn.textContent = 'Recording is not available in this browser'; }
  recBtn.addEventListener('click', async () => {
    if (rec && rec.state === 'recording') { rec.stop(); return; }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({
      // raw microphone audio: the browser's noise suppression, echo cancellation and auto-gain rewrite the signal the detector reads
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    }); }
    catch { say('Microphone access was refused. Allow it in the browser, or upload a file instead.', true); return; }
    chunks = [];
    rec = new MediaRecorder(stream, MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? { mimeType: 'audio/webm;codecs=opus', audioBitsPerSecond: 128000 } : undefined);
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      clearInterval(timer);
      recBtn.setAttribute('aria-pressed', 'false');
      recBtn.textContent = 'Record again';
      $('rec-time').textContent = '';
      try {
        const wav = await toWav(new Blob(chunks, { type: rec.mimeType }));
        setClip(wav, `recording-${new Date().toISOString().slice(11, 19).replaceAll(':', '')}.wav`);
      } catch { say('The recording could not be decoded. Try again, or upload a file.', true); }
    };
    rec.start();
    t0 = Date.now();
    recBtn.setAttribute('aria-pressed', 'true');
    recBtn.textContent = 'Stop recording';
    timer = setInterval(() => { const s = (Date.now() - t0) / 1000; $('rec-time').textContent = `${s.toFixed(1)} s`; if (s > 120) rec.stop(); }, 100);
  });

  async function toWav(blob) {
    const ac = new AudioContext();
    const buf = await ac.decodeAudioData(await blob.arrayBuffer());
    ac.close();
    const sr = 16000;
    const off = new OfflineAudioContext(1, Math.ceil(buf.duration * sr), sr);
    const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
    const pcm = (await off.startRendering()).getChannelData(0);
    const out = new DataView(new ArrayBuffer(44 + pcm.length * 2));
    const str = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
    str(0, 'RIFF'); out.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
    out.setUint32(24, sr, true); out.setUint32(28, sr * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
    str(36, 'data'); out.setUint32(40, pcm.length * 2, true);
    pcm.forEach((v, i) => out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 0x7fff, true));
    return new Blob([out], { type: 'audio/wav' });
  }

  // checking
  const states = ['st-empty', 'st-loading', 'st-error', 'st-full'];
  const show = (id) => { states.forEach((s) => { $(s).hidden = s !== id; }); $('result').setAttribute('aria-busy', String(id === 'st-loading')); };

  $('check-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!clip) { say('Choose or record a clip first.', true); return; }
    const btn = $('check-btn');
    btn.disabled = true; btn.setAttribute('aria-busy', 'true'); btn.textContent = 'Checking';
    show('st-loading');
    const body = new FormData(); body.append('file', clip.blob, clip.name);
    try {
      const r = await fetch('/v1/voice/check', { method: 'POST', body });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(errorText(r.status, j.detail));
      draw(j);
    } catch (err) {
      $('err-msg').textContent = err.message || 'The server did not answer. Check that it is running and try again.';
      show('st-error');
    } finally {
      btn.disabled = false; btn.removeAttribute('aria-busy'); btn.textContent = 'Check this voice';
    }
  });

  function errorText(status, detail) {
    if (status === 413) return `The file is larger than ${info.max_upload_mb} MB.`;
    if (status === 415) return 'That file type is not accepted.';
    if (status === 422) return 'The audio could not be decoded. It may be damaged, silent or not audio at all.';
    if (status === 503) return 'The model is not loaded on this server yet.';
    return typeof detail === 'string' ? detail : `The server answered with error ${status}.`;
  }

  function draw(j) {
    last = j;
    $('score').textContent = j.score.toFixed(2);
    $('verdict').dataset.label = j.label;
    $('label').textContent = NAMES[j.label] || j.label;
    $('statement').textContent = j.statement;
    $('action').textContent = (info.actions && info.actions[j.label]) || '';
    $('sha').textContent = j.sha256;
    $('ts').textContent = j.timestamp.replace('T', ' ');
    $('dur').textContent = `${j.duration_s.toFixed(2)} s`;
    $('ver').textContent = j.model_version;
    $('dur-end').textContent = `${j.duration_s.toFixed(1)} s`;
    show('st-full');

    const pin = $('pin');
    requestAnimationFrame(() => { pin.style.setProperty('--x', `${j.score * pin.parentElement.clientWidth}px`); });

    const plot = $('trace');
    plot.replaceChildren();
    const { low, high } = info.bands;
    [low, high].forEach((v) => { const l = document.createElement('span'); l.className = 'trace__line'; l.style.bottom = `${v * 100}%`; plot.append(l); });
    const D = Math.max(j.duration_s, 0.01);
    j.segments.forEach((s) => {
      const b = document.createElement('span');
      b.className = 'trace__seg';
      b.style.left = `${(s.start_s / D) * 100}%`;
      b.style.width = `${((s.end_s - s.start_s) / D) * 100}%`;
      b.title = `${s.start_s.toFixed(1)} to ${s.end_s.toFixed(1)} s: ${s.score.toFixed(3)}`;
      plot.append(b);
      requestAnimationFrame(() => b.style.setProperty('--s', String(Math.max(s.score, 0.02))));
    });
    plot.setAttribute('aria-label', j.segments.map((s) => `${s.start_s.toFixed(1)} to ${s.end_s.toFixed(1)} seconds, ${s.score.toFixed(2)}`).join('; '));
  }

  $('copy-btn').addEventListener('click', async () => {
    if (!last) return;
    try { await navigator.clipboard.writeText(JSON.stringify(last, null, 2)); $('copy-help').textContent = 'Copied.'; }
    catch { $('copy-help').textContent = 'The browser blocked the clipboard.'; }
  });

  window.addEventListener('resize', () => { if (last) $('pin').style.setProperty('--x', `${last.score * $('pin').parentElement.clientWidth}px`); });
})();
