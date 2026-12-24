// Browser recording state-machine tests; no microphone, network or patient recordings.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require('node:path').join(__dirname, '../../demo/voice.js'), 'utf8');
const flush = () => new Promise(resolve => setImmediate(resolve));

function setup({backend = 'gigaam', consent = true, failOnce = false, getUserMedia, decode} = {}) {
  const elements = new Map(), errors = [], requests = [], stopped = [], urls = [];
  const state = {ready: true, busy: false, epoch: 1, cid: 'conversation-a'};
  const caps = {enabled: true, backend, external_audio_consent: consent, user_ai_consent: consent, backends: {deepgram: true, gigaam: true}, behavioral_signals: true, max_seconds: 90, backend_max_seconds: {deepgram:90, gigaam:60}, max_bytes: 8388608};
  let now = 1000, tick = null, cutoff = null;
  class FakeDate extends Date { static now() { return now; } }
  const el = name => {
    if (!elements.has(name)) elements.set(name, {value: '', checked: false, hidden: false, disabled: false,
      textContent: '', dataset: {}, paused: true, currentTime: 0, duration: Infinity,
      pause() { this.paused = true; this.onpause?.(); }, async play() { this.paused = false; this.onplay?.(); },
      setAttribute() {}, removeAttribute() {}});
    return elements.get(name);
  };
  const track = () => ({getTracks: () => [{stop: () => stopped.push(true)}]});
  const recorders = [];
  class Recorder {
    static isTypeSupported() { return true; }
    constructor(stream, options) { recorders.push(this); this.mimeType = options.mimeType; this.state = 'inactive'; }
    start() { this.state = 'recording'; }
    stop() {
      this.state = 'inactive';
      queueMicrotask(() => {
        this.ondataavailable?.({data: new Blob(['audio'], {type: this.mimeType})});
        this.onstop?.();
      });
    }
  }
  class Decoder {
    constructor(channels, length, rate) { assert.equal(rate, 16000); }
    async decodeAudioData(data) {
      if (decode) return decode(data);
      return decoded(60);
    }
  }
  const context = vm.createContext({
    document: {getElementById: id => el(id.replace('voice-', '')), addEventListener() {}},
    window: {isSecureContext: true, MediaRecorder: Recorder, OfflineAudioContext: Decoder, addEventListener() {}},
    navigator: {mediaDevices: {getUserMedia: getUserMedia || (async () => track())}},
    MediaRecorder: Recorder, Blob, URLSearchParams, Date: FakeDate, crypto: require('node:crypto').webcrypto,
    URL: {createObjectURL: () => 'blob:test', revokeObjectURL: value => urls.push(value)},
    localStorage: {getItem() { return null; }, setItem() {}},
    setInterval(callback) { tick = callback; return 1; }, clearInterval() { tick = null; },
    performance: {now: () => now},
    setTimeout(callback, ms) { cutoff = {callback, at: now + ms}; return 2; },
    clearTimeout() { cutoff = null; },
  });
  vm.runInContext(source + '\nglobalThis.client = voice;', context);
  const client = context.client;
  const hooks = {
    context: () => state,
    safe: async fn => { try { return await fn(); } catch (error) { errors.push(error.message); } },
    notice: text => errors.push(text),
    api: async (path, options) => {
      if (path === '/voice/config') return {...caps, backends: {...caps.backends}};
      requests.push({path, options});
      if (failOnce) { failOnce = false; throw Error('Network interrupted'); }
      return {user_message: {metadata: {voice: {emotion: {status: 'available'}}}}};
    },
    deliver: async (label, request) => {
      client.setBusy(true);
      try { return await request(); } finally { client.setBusy(false); }
    },
  };
  client.init(hooks);
  return {
    client, el, state, errors, requests, stopped, urls, track, caps, hooks, recorders,
    get cutoff() { return cutoff; },
    advance(value, interval = true) {
      now += value;
      if (cutoff && now >= cutoff.at) cutoff.callback();
      if (interval) tick?.();
    },
  };
}

function decoded(seconds, samples = new Float32Array(seconds * 16000)) {
  return {sampleRate: 16000, numberOfChannels: 1, length: samples.length, getChannelData: () => samples};
}

async function record(fixture) {
  await fixture.client.refresh();
  await fixture.el('record').onclick();
  assert.equal(fixture.client.active, true);
  fixture.advance(2000);
  await fixture.el('record').onclick();
  await flush();
  assert.equal(fixture.client.active, false);
  assert.equal(fixture.el('draft').hidden, false);
}

test('a failed send retains the same blob and idempotency key for retry', async () => {
  const f = setup({failOnce: true});
  await record(f);
  assert.equal(f.stopped.length, 1);
  await f.el('send').onclick();
  assert.equal(f.el('draft').hidden, false);
  await f.el('send').onclick();
  assert.equal(f.requests.length, 2);
  assert.equal(f.requests[0].path, f.requests[1].path);
  assert.equal(f.requests[0].options.body, f.requests[1].options.body);
  assert.equal(f.requests[0].options.headers['Content-Type'], 'audio/webm;codecs=opus');
  assert.equal(f.el('draft').hidden, true);
  assert.equal(f.urls.length, 1);
});

test('a stale voice retry stays playable without offering an endless resend loop', async () => {
  const f = setup();
  await record(f);
  let attempts = 0;
  f.hooks.api = async () => {
    attempts++;
    throw Object.assign(Error('saved'), {status: 409, detail: {code: 'message_outdated'}});
  };
  await f.el('send').onclick();
  assert.equal(f.el('send').disabled, true);
  assert.equal(f.el('play').disabled, false);
  assert.match(f.el('status').textContent, /Расшифровка уже в чате/);
  await f.el('send').onclick();
  assert.equal(attempts, 1);
  f.el('cancel').onclick();
  assert.equal(f.client.hasDraft, false);
});

test('reset after a profile change releases audio and cannot send the old draft', async () => {
  const f = setup();
  await record(f);
  f.state.epoch++; f.state.cid = 'conversation-b';
  f.client.reset();
  await f.el('send').onclick();
  assert.equal(f.requests.length, 0);
  assert.equal(f.el('draft').hidden, true);
  assert.equal(f.el('record').hidden, true); // previous profile's consent is not reused
});

test('a late microphone permission grant cannot attach to another profile', async () => {
  const pending = [];
  const f = setup({backend: 'gigaam', consent: false, getUserMedia: () => new Promise(resolve => pending.push(resolve))});
  await f.client.refresh();
  const oldStart = f.el('record').onclick();
  f.state.epoch++; f.client.reset(); await f.client.refresh();
  const newStart = f.el('record').onclick();
  pending[0](f.track()); await oldStart;
  assert.equal(f.client.active, true); // second permission request is still pending
  assert.equal(f.stopped.length, 1);
  pending[1](f.track()); await newStart;
  assert.equal(f.client.active, true);
  f.client.reset();
  assert.equal(f.stopped.length, 2);
});

test('Deepgram requires explicit audio consent before opening the microphone', async () => {
  const f = setup({backend: 'deepgram', consent: false});
  await f.client.refresh(); await f.el('record').onclick();
  assert.equal(f.client.active, false);
  assert.match(f.errors[0], /разреши внешнюю обработку/);
  assert.equal(f.requests.length, 0);
});

test('GigaAM can send a recording without external audio consent', async () => {
  const f = setup({consent: false});
  await f.client.refresh();
  assert.match(f.el('record').title, /59,9 сек/);
  await record(f); await f.el('send').onclick();
  assert.equal(f.requests.length, 1);
  assert.match(f.requests[0].path, /backend=gigaam/);
  assert.match(f.requests[0].path, /external_audio_consent=false/);
});

test('a minute-long GigaAM recording stays one draft when the next backend changes', async () => {
  const f = setup();
  await f.client.refresh(); await f.el('record').onclick();
  f.advance(30000);
  assert.equal(f.el('time').textContent, '0:30 / 0:59,9');
  f.caps.backend = 'deepgram';
  await f.client.refresh(); f.advance(28000);
  assert.equal(f.client.active, true);
  assert.equal(f.el('time').textContent, '0:58 / 0:59,9');
  assert.equal(f.el('time').dataset.ending, 'true');
  f.advance(1899);
  assert.equal(f.el('time').textContent, '0:59,8 / 0:59,9');
  assert.equal(f.client.active, true);
  f.advance(1, false); await flush(); // Независимый от отрисовки таймера автостоп.
  assert.equal(f.client.active, false);
  assert.equal(f.client.hasDraft, true);
  assert.match(f.el('status').textContent, /предел 59,9 сек/);
  assert.equal(f.el('time').textContent, '0:59,9');
  assert.equal(f.stopped.length, 1);
  assert.equal(f.cutoff, null);
  assert.equal(f.requests.length, 0);
  await f.el('send').onclick();
  assert.equal(f.requests.length, 1);
  assert.match(f.requests[0].path, /backend=gigaam/);
  assert.match(f.el('record').title, /90 сек/);
  await record(f); await f.el('send').onclick();
  assert.match(f.requests[1].path, /backend=deepgram/);
});

test('a late timer trims actual PCM to 59.9 s and keeps the final MediaRecorder chunk', async () => {
  const f = setup({decode: buffer => {
    assert.equal(new TextDecoder().decode(buffer), 'start-audio');
    const samples = new Float32Array(65 * 16000);
    samples[958399] = 0.5;
    samples[958400] = -1;
    return decoded(65, samples);
  }});
  await f.client.refresh(); await f.el('record').onclick();
  f.recorders[0].ondataavailable({data: new Blob(['start-'])});
  f.advance(65000); await flush();
  assert.equal(f.client.active, false);
  assert.equal(f.client.hasDraft, true);
  assert.equal(f.requests.length, 0);
  assert.equal(f.stopped.length, 1);
  await f.el('send').onclick();
  const {headers, body} = f.requests[0].options;
  assert.equal(headers['Content-Type'], 'audio/wav');
  const wav = Buffer.from(await body.arrayBuffer());
  assert.equal(wav.toString('ascii', 0, 4), 'RIFF');
  assert.equal(wav.readUInt32LE(4), wav.length - 8);
  assert.equal(wav.toString('ascii', 8, 16), 'WAVEfmt ');
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt32LE(24), 16000);
  assert.equal(wav.readUInt16LE(34), 16);
  assert.equal(wav.toString('ascii', 36, 40), 'data');
  assert.equal(wav.readUInt32LE(40), 958400 * 2);
  assert.equal(wav.length, 44 + 958400 * 2);
  assert.equal(wav.readInt16LE(wav.length - 2), 16384);
});

test('new profile recording survives completion of a cancelled duration check', async () => {
  let finish;
  const f = setup({decode: () => new Promise(resolve => {finish = resolve;})});
  await f.client.refresh(); await f.el('record').onclick();
  f.advance(59900); await flush();
  assert.equal(f.stopped.length, 1);
  assert.equal(f.client.hasDraft, false);
  assert.equal(f.el('send').hidden, true);
  f.client.reset(); f.state.epoch++; f.state.cid = 'another';
  await f.client.refresh(); await f.el('record').onclick();
  finish(decoded(61)); await flush();
  assert.equal(f.client.active, true);
  assert.equal(f.client.hasDraft, false);
  assert.equal(f.stopped.length, 1);
  assert.ok(f.cutoff);
  f.client.reset();
  assert.equal(f.stopped.length, 2);
  assert.equal(f.cutoff, null);
});

test('decoding failure and oversized clipped WAV cannot be sent', async () => {
  for (const [options, expected] of [
    [{decode: () => {throw Error('private failure');}}, /не смог проверить длительность/],
    [{}, /слишком большая/],
  ]) {
    const f = setup(options);
    f.caps.max_bytes = 1024;
    await f.client.refresh(); await f.el('record').onclick();
    f.advance(59900); await flush();
    assert.equal(f.client.active, false);
    assert.equal(f.client.hasDraft, false);
    assert.match(f.errors[0], expected);
    assert.equal(f.stopped.length, 1);
    await f.el('send').onclick();
    assert.equal(f.requests.length, 0);
  }
});

test('a stricter GigaAM upload limit also applies to the automatic stop', async () => {
  const f = setup();
  f.caps.backend_max_seconds.gigaam = 30;
  await f.client.refresh(); await f.el('record').onclick();
  f.advance(29800);
  assert.equal(f.client.active, true);
  f.advance(100); await flush();
  assert.equal(f.el('time').textContent, '0:29,9');
  await f.el('send').onclick();
  assert.equal(f.requests[0].options.body.size, 44 + 29900 * 32);
});

test('Deepgram retains its guard and uses original audio without conversion', async () => {
  const f = setup({backend: 'deepgram', decode: () => {throw Error();}});
  await f.client.refresh(); await f.el('record').onclick();
  f.advance(60000);
  assert.equal(f.client.active, true);
  assert.equal(f.el('time').textContent, '1:00 / 1:30');
  f.advance(29000); await flush();
  assert.equal(f.client.active, false);
  await f.el('send').onclick();
  assert.equal(f.requests[0].options.body.type, 'audio/webm;codecs=opus');
});

const pointer = {button: 0, isPrimary: true, pointerId: 7, preventDefault() {}};
test('hold and release stops recording and makes a preview without sending', async () => {
  const f = setup(); await f.client.refresh();
  await f.el('record').onpointerdown(pointer);
  assert.equal(f.client.active, true);
  f.advance(1200); f.el('record').onpointerup(pointer); await flush();
  assert.equal(f.client.active, false); assert.equal(f.el('draft').hidden, false);
  assert.equal(f.requests.length, 0); assert.equal(f.stopped.length, 1);
  await f.el('play').onclick(); assert.equal(f.el('preview').paused, false);
  await f.el('play').onclick(); assert.equal(f.el('preview').paused, true);
});

test('release while microphone permission is pending never starts unattended recording', async () => {
  let resolve;
  const f = setup({getUserMedia: () => new Promise(done => {resolve = done;})});
  await f.client.refresh(); const opening = f.el('record').onpointerdown(pointer);
  f.advance(1200); f.el('record').onpointerup(pointer);
  resolve(f.track()); await opening;
  assert.equal(f.client.active, false); assert.equal(f.stopped.length, 1);
  assert.equal(f.el('draft').hidden, true);
});

test('short tap records hands-free and a second tap stops without a duplicate click', async () => {
  const f = setup(); await f.client.refresh(); await f.el('record').onpointerdown(pointer);
  f.advance(100); f.el('record').onpointerup(pointer);
  await f.el('record').onclick({detail: 1}); assert.equal(f.client.active, true);
  f.advance(2000);
  await f.el('record').onpointerdown(pointer); f.advance(100); f.el('record').onpointerup(pointer); await flush();
  assert.equal(f.client.active, false); assert.equal(f.el('draft').hidden, false);
});

test('a recording shorter than a second is dropped with an explanation instead of a doomed upload', async () => {
  const f = setup(); await f.client.refresh(); await f.el('record').onclick();
  f.advance(400); await f.el('record').onclick(); await flush();
  assert.equal(f.client.active, false); assert.equal(f.client.hasDraft, false);
  assert.equal(f.el('draft').hidden, true); assert.equal(f.stopped.length, 1);
  assert.match(f.errors[0], /слишком короткая/);
});

test('an unconfigured recogniser explains itself instead of a silently disabled button', async () => {
  const f = setup(); f.caps.backends.gigaam = false; await f.client.refresh();
  assert.equal(f.el('record').hidden, false); assert.equal(f.el('record').disabled, false);
  await f.el('record').onclick();
  assert.equal(f.client.active, false); assert.match(f.errors[0], /распознаватель не настроен/);
});

test('a rejected recording asks to re-record while a transient failure offers a retry', async () => {
  const f = setup(); await record(f);
  const original = f.hooks.api;
  f.hooks.api = async () => {throw Object.assign(Error('Речь не распознана'), {status: 422});};
  await f.el('send').onclick();
  assert.equal(f.client.hasDraft, true); assert.match(f.el('status').textContent, /запиши заново/);
  f.hooks.api = async () => {throw Object.assign(Error('busy'), {status: 429});};
  await f.el('send').onclick();
  assert.match(f.el('status').textContent, /можно повторить/);
  f.hooks.api = original; await f.el('send').onclick();
  assert.equal(f.requests.length, 1); assert.equal(f.client.hasDraft, false);
});

test('disabling voice removes all controls and releases an active microphone', async () => {
  const f = setup(); await f.client.refresh(); await f.el('record').onclick();
  f.caps.enabled = false; await f.client.refresh();
  assert.equal(f.client.active, false); assert.equal(f.el('record').hidden, true);
  assert.equal(f.el('draft').hidden, true); assert.equal(f.stopped.length, 1);
  assert.equal(f.el('chat-form').dataset.voice, undefined);
});

test('pointer cancellation drops recording without an upload', async () => {
  const f = setup(); await f.client.refresh(); await f.el('record').onpointerdown(pointer);
  f.el('record').onpointercancel(); await flush();
  assert.equal(f.client.active, false); assert.equal(f.el('draft').hidden, true);
  assert.equal(f.requests.length, 0);
});

test('pointer cancellation explains that the recording was dropped', async () => {
  const f = setup(); await f.client.refresh(); await f.el('record').onpointerdown(pointer);
  await flush(); f.el('record').onpointercancel(); await flush();
  assert.equal(f.client.active, false);
  assert.ok(f.errors.some(text => text.includes('прервана')));
  // Обычное отпускание кнопки прерыванием не считается.
  const g = setup(); await g.client.refresh(); await g.el('record').onpointerdown(pointer); await flush();
  g.advance(2000); g.el('record').onpointerup(pointer); g.el('record').onlostpointercapture(); await flush();
  assert.equal(g.el('draft').hidden, false); assert.equal(g.errors.length, 0);
});

test('a transient configuration polling failure preserves the unsent recording', async () => {
  const f = setup(); await record(f);
  const original = f.hooks.api;
  f.hooks.api = async () => {throw Error('temporary connection failure');};
  await f.client.refresh();
  assert.equal(f.client.hasDraft, true); assert.equal(f.urls.length, 0);
  f.hooks.api = original; await f.el('send').onclick();
  assert.equal(f.requests.length, 1);
});

test('an access revocation clears the private draft', async () => {
  const f = setup(); await record(f);
  f.hooks.api = async () => {throw Object.assign(Error('profile deleted'), {status: 410});};
  await f.client.refresh();
  assert.equal(f.client.hasDraft, false); assert.equal(f.urls.length, 1);
});

test('an older configuration response cannot reenable a disabled widget', async () => {
  const f = setup(); let resolve, calls = 0;
  f.hooks.api = () => ++calls === 1 ? new Promise(done=>{resolve=done;}) : Promise.resolve({...f.caps, enabled:false});
  const old = f.client.refresh(); await f.client.refresh();
  resolve({...f.caps}); await old;
  assert.equal(f.el('record').hidden, true);
});
