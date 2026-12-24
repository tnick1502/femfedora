'use strict';
const voice = (() => {
  const el = id => document.getElementById('voice-' + id);
  const MIN_SECONDS = 1; // Сервер отклоняет записи короче 0,5 с; не тратим на них попытку и трафик.
  const GIGAAM_MAX_MS = 59_900;
  const PCM_RATE = 16000;
  let hooks, config = null, recorder = null, stream = null, timer = null, chunks = [], bytes = 0;
  let draft = null, preview = '', serial = 0, cutoff = null, busy = false, opening = false;
  let press = null, stopAfterOpen = false, recordingBackend = '', limitReached = false;
  let configEpoch = null;
  let configRequest = 0;
  const backend = () => recordingBackend || config?.backend;
  const uploadLimit = () => config.backend_max_seconds[backend()];
  const recordLimitMs = () => backend() === 'gigaam' ? Math.min(GIGAAM_MAX_MS, uploadLimit() * 1000 - 100) : (uploadLimit() - 1) * 1000;
  const limitText = () => String(backend() === 'gigaam' ? recordLimitMs() / 1000 : uploadLimit()).replace('.', ',');
  function clock(value) {
    const tenths = Math.floor(Math.max(0, value) * 10);
    const whole = `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, '0')}`;
    return backend() === 'gigaam' && tenths >= Math.floor(recordLimitMs() / 1000) * 10 ? `${whole},${tenths % 10}` : whole;
  }
  const say = text => { el('status').textContent = text; };
  function stopTracks() {
    stream?.getTracks().forEach(track => track.stop()); stream = null;
    clearInterval(timer); timer = null; clearTimeout(cutoff); cutoff = null;
  }
  // Таймер может опоздать в занятой вкладке, а кодек — дописать последний фрейм.
  // Для записей у предела и предпросмотр, и отправка используют один срез PCM.
  async function boundedWav(blob, limitMs) {
    const Decoder = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const decoder = new Decoder(1, 1, PCM_RATE);
    const audio = await decoder.decodeAudioData(await blob.arrayBuffer());
    const count = Math.min(audio.length, Math.floor(limitMs * PCM_RATE / 1000));
    if (!count || audio.sampleRate !== PCM_RATE || !audio.numberOfChannels) throw Error();
    const channels = Array.from({length: audio.numberOfChannels}, (_, i) => audio.getChannelData(i));
    const wav = new DataView(new ArrayBuffer(44 + count * 2));
    const tag = (at, text) => { for (let i = 0; i < text.length; i++) wav.setUint8(at + i, text.charCodeAt(i)); };
    tag(0, 'RIFF'); wav.setUint32(4, wav.byteLength - 8, true); tag(8, 'WAVEfmt ');
    wav.setUint32(16, 16, true); wav.setUint16(20, 1, true); wav.setUint16(22, 1, true);
    wav.setUint32(24, PCM_RATE, true); wav.setUint32(28, PCM_RATE * 2, true);
    wav.setUint16(32, 2, true); wav.setUint16(34, 16, true); tag(36, 'data'); wav.setUint32(40, count * 2, true);
    for (let i = 0; i < count; i++) {
      let sum = 0;
      for (const channel of channels) sum += channel[i];
      wav.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, Math.round(sum / channels.length * 32768))), true);
    }
    return {blob: new Blob([wav], {type: 'audio/wav'}), seconds: count / PCM_RATE};
  }
  function releasePreview() {
    el('preview').pause(); el('preview').removeAttribute('src');
    if (preview) URL.revokeObjectURL(preview);
    preview = ''; el('play-icon').setAttribute('href', '#i-play');
  }
  function update() {
    if (!hooks) return;
    const context = hooks.context(), active = !!recorder || opening;
    const supported = !!navigator.mediaDevices?.getUserMedia && !!window.MediaRecorder && window.isSecureContext;
    const shown = !!config?.enabled && configEpoch === context.epoch && context.ready && supported;
    const available = !!config?.backends[backend()];
    el('record').hidden = !shown || !!draft;
    // Недоступный распознаватель не блокирует кнопку молча: нажатие объясняет причину.
    el('record').disabled = busy || recorder?.state === 'inactive';
    el('record').setAttribute('aria-disabled', String(!available));
    el('record').setAttribute('aria-pressed', String(active));
    el('record').setAttribute('aria-label', active ? 'Остановить запись' : 'Записать голосовое сообщение');
    el('record').title = active ? 'Остановить запись' : available ? `Удерживай для записи · до ${limitText()} сек. Клик — запись без удержания` : 'Голосовой ввод сейчас недоступен';
    el('record-icon').setAttribute('href', active ? '#i-stop' : '#i-mic');
    el('draft').hidden = !shown || !(active || draft);
    el('cancel').disabled = busy; el('send').hidden = !draft; el('send').disabled = busy || !!draft?.outdated;
    el('play').hidden = !draft; el('play').disabled = busy;
    el('wave').hidden = !active; el('progress').hidden = !draft;
    const form = document.getElementById('chat-form');
    if (shown && (active || draft)) form.dataset.voice = draft ? 'ready' : 'recording';
    else delete form.dataset.voice;
    document.getElementById('message').required = !(shown && (active || draft));
    if (!active) { el('time').textContent = clock(draft?.seconds || 0); delete el('time').dataset.ending; }
  }
  function reset() {
    serial++; opening = false; stopAfterOpen = false; press = null; limitReached = false;
    if (recorder && recorder.state !== 'inactive') { recorder.onstop = null; recorder.stop(); }
    recorder = null; stopTracks(); chunks = []; bytes = 0; draft = null; recordingBackend = '';
    releasePreview(); el('progress').value = 0; say(''); update();
  }
  function stop() {
    if (opening && !recorder) { stopAfterOpen = true; return; }
    if (recorder?.state === 'recording') recorder.stop();
    stopTracks();
  }
  async function start() {
    const context = hooks.context();
    if (busy || context.busy || opening || recorder || draft) return;
    if (!context.ready || !config?.enabled || configEpoch !== context.epoch) return;
    if (!config.backends[config.backend]) throw Error('Голосовой ввод сейчас недоступен: выбранный распознаватель не настроен. Проверь раздел «Модели».');
    if (config.backend === 'deepgram' && !(config.external_audio_consent && config.user_ai_consent)) {
      hooks.openSettings?.(); throw Error('В настройках AI разреши внешнюю обработку сообщений и аудио.');
    }
    const mine = ++serial; opening = true; stopAfterOpen = false; limitReached = false; recordingBackend = config.backend; update();
    say('Подключаем микрофон…');
    try {
      const acquired = await navigator.mediaDevices.getUserMedia({audio: true});
      if (mine !== serial || hooks.context().epoch !== context.epoch || !config?.enabled) { acquired.getTracks().forEach(t => t.stop()); return; }
      stream = acquired;
      if (stopAfterOpen) {
        // Кнопку отпустили раньше, чем включился микрофон: запись без присмотра не начинается.
        reset(); hooks.notice('Микрофон не успел включиться. Нажми ещё раз и говори, когда пойдёт таймер.'); return;
      }
      const mime = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg;codecs=opus'].find(type => MediaRecorder.isTypeSupported(type));
      recorder = new MediaRecorder(stream, mime ? {mimeType: mime} : undefined);
      const active = recorder, started = performance.now(), startedAt = Date.now();
      const elapsedMs = () => Math.max(performance.now() - started, Date.now() - startedAt);
      chunks = []; bytes = 0;
      active.ondataavailable = event => {
        if (mine !== serial || !event.data.size) return;
        bytes += event.data.size;
        if (bytes > config.max_bytes) { reset(); hooks.notice('Запись слишком большая. Запиши сообщение короче.', true); return; }
        chunks.push(event.data);
      };
      active.onerror = () => { if (mine === serial) { reset(); hooks.notice('Не удалось записать звук. Проверь микрофон и попробуй ещё раз.', true); } };
      active.onstop = async () => {
        if (mine !== serial) return;
        stopTracks(); press = null;
        let blob = new Blob(chunks, {type: active.mimeType || mime || 'audio/webm'}), seconds = elapsedMs() / 1000;
        chunks = [];
        if (!blob.size) { reset(); hooks.notice('Запись пустая. Попробуй ещё раз.', true); return; }
        if (recordingBackend === 'gigaam' && (limitReached || seconds * 1000 >= recordLimitMs() - 1000)) {
          say('Готовим запись для прослушивания…'); update();
          try { ({blob, seconds} = await boundedWav(blob, recordLimitMs())); }
          catch {
            if (mine === serial) { reset(); hooks.notice('Браузер не смог проверить длительность записи. Запиши сообщение короче или напиши текстом.', true); }
            return;
          }
          if (mine !== serial) return;
          if (blob.size > config.max_bytes) { reset(); hooks.notice('Запись слишком большая. Запиши сообщение короче.', true); return; }
          if (seconds * 1000 >= recordLimitMs()) limitReached = true;
        }
        recorder = null;
        if (seconds < MIN_SECONDS) { reset(); hooks.notice('Запись слишком короткая. Удерживай кнопку, пока говоришь, или нажми ещё раз, чтобы остановить.', true); return; }
        draft = {blob, backend: recordingBackend, id: crypto.randomUUID(), epoch: context.epoch, cid: context.cid, seconds};
        preview = URL.createObjectURL(blob); el('preview').src = preview;
        say(limitReached ? `Достигнут предел ${limitText()} сек. Прослушай запись и отправь её или удали.` : 'Запись готова. Прослушай её и отправь или удали.'); update();
      };
      active.start(1000); say('Идёт запись. Отпусти или нажми ещё раз — остановится.');
      const finish = () => {
        if (mine !== serial || active.state !== 'recording') return;
        limitReached = true; stop();
      };
      const tick = () => {
        if (mine !== serial || active.state !== 'recording') return;
        const max = recordingBackend === 'gigaam' ? recordLimitMs() / 1000 : uploadLimit();
        const elapsed = elapsedMs();
        el('time').textContent = `${clock(Math.min(elapsed / 1000, max))} / ${clock(max)}`;
        if (elapsed >= (max - 6) * 1000) el('time').dataset.ending = 'true';
        if (elapsed >= recordLimitMs()) finish();
      };
      cutoff = setTimeout(finish, Math.max(0, recordLimitMs() - elapsedMs()));
      timer = setInterval(tick, 100); tick();
    } catch (error) {
      if (mine !== serial) return;
      reset();
      throw Error(error.name === 'NotAllowedError' ? 'Разреши доступ к микрофону в настройках браузера.' : 'Микрофон недоступен. Проверь подключение и разрешения браузера.');
    } finally { if (mine === serial) { opening = false; update(); } }
  }
  async function send() {
    if (!draft || draft.outdated || busy || hooks.context().busy) return;
    const item = draft, context = hooks.context();
    if (item.epoch !== context.epoch || item.cid !== context.cid) { reset(); return; }
    if (item.backend === 'gigaam' && item.seconds * 1000 > recordLimitMs()) {
      say('Изменился предел длительности. Удали запись и запиши сообщение короче.'); return;
    }
    el('preview').pause(); say('Распознаём речь и готовим ответ…');
    const params = new URLSearchParams({client_message_id: item.id, backend: item.backend, external_audio_consent: String(!!config?.external_audio_consent)});
    try {
      const result = await hooks.deliver('Голосовое сообщение · распознаём речь…', () => hooks.api(`/conversations/${item.cid}/voice-messages?${params}`, {method: 'POST', body: item.blob, headers: {'Content-Type': item.blob.type}}));
      if (item.epoch !== hooks.context().epoch) return;
      reset();
      if (result?.user_message?.metadata?.voice?.emotion?.status === 'unavailable') hooks.notice('Сообщение отправлено. Анализ интонации недоступен — ответ подготовлен по тексту.');
    } catch (error) {
      if (draft === item && error.detail?.code === 'message_outdated') {
        item.outdated = true;
        say('Расшифровка уже в чате. Удали черновик, чтобы отправить новое сообщение.');
        update();
        throw error;
      }
      // 4xx с этой записью (не распознана, слишком длинная, повреждена) повтор не исправит.
      const rerecord = [413, 415, 422].includes(error.status);
      if (item.epoch === hooks.context().epoch) say(rerecord ? 'Эту запись отправить не получится. Удали её и запиши заново или напиши текстом.' : 'Не отправлено. Запись сохранена — можно повторить отправку или удалить её.');
      throw error;
    }
  }
  return {
    init(options) {
      hooks = options;
      el('record').onclick = event => {
        if (event?.detail > 0) return;
        return hooks.safe(async () => recorder || opening ? stop() : start());
      };
      el('record').onpointerdown = event => {
        if (event.button !== 0 || !event.isPrimary || busy) return;
        event.preventDefault(); press = {id: event.pointerId, at: Date.now(), alreadyRecording: !!recorder || opening};
        el('record').setPointerCapture?.(event.pointerId);
        if (!recorder && !opening) return hooks.safe(start);
      };
      el('record').onpointerup = event => {
        if (!press || press.id !== event.pointerId) return;
        const held = Date.now() - press.at >= 300, wasRecording = press.alreadyRecording; press = null;
        if (held || wasRecording) stop();
      };
      // Системный жест, звонок или окно разрешений обрывают удержание: запись удаляется,
      // но не молча — иначе непонятно, почему сказанное пропало.
      const interrupted = () => {
        if (!press) return;
        const lost = !!recorder || opening; reset();
        if (lost) hooks.notice('Запись прервана и удалена. Нажми на микрофон ещё раз.');
      };
      el('record').onpointercancel = interrupted;
      el('record').onlostpointercapture = interrupted;
      // Долгое удержание на телефоне не должно открывать системное меню поверх записи.
      el('record').oncontextmenu = event => event.preventDefault();
      el('cancel').onclick = reset; el('send').onclick = () => hooks.safe(send);
      el('play').onclick = () => hooks.safe(async () => {
        if (el('preview').paused) await el('preview').play(); else el('preview').pause();
      });
      el('preview').onplay = () => { el('play-icon').setAttribute('href', '#i-pause'); el('play').setAttribute('aria-label', 'Приостановить прослушивание'); };
      el('preview').onpause = el('preview').onended = () => { el('play-icon').setAttribute('href', '#i-play'); el('play').setAttribute('aria-label', 'Прослушать запись'); };
      el('preview').ontimeupdate = () => {
        const audio = el('preview'), duration = Number.isFinite(audio.duration) ? audio.duration : draft?.seconds || 1;
        // До начала и после конца прослушивания видна длительность записи, а не 0:00.
        const idle = audio.paused && (!audio.currentTime || audio.ended);
        el('progress').value = idle ? 0 : Math.min(1, audio.currentTime / Math.max(duration, .1));
        el('time').textContent = clock(idle ? draft?.seconds || 0 : audio.currentTime);
      };
      document.addEventListener('keydown', event => { if (event.key === 'Escape' && (draft || recorder || opening) && !busy) reset(); });
      document.addEventListener('visibilitychange', () => { if (document.hidden && (recorder || opening)) stop(); });
      window.addEventListener('pagehide', reset); update();
    },
    async refresh() {
      if (!hooks.context().ready) return;
      const epoch = hooks.context().epoch, request = ++configRequest;
      try {
        const result = await hooks.api('/voice/config');
        if (epoch !== hooks.context().epoch || request !== configRequest) return;
        config = result; configEpoch = epoch; if (!config.enabled) reset();
      } catch (error) {
        if (epoch !== hooks.context().epoch || request !== configRequest) return;
        // A transient polling failure must not destroy a recorded, unsent message.
        // Actual sends are still authorized by the server against current preferences.
        if ([401,403,410].includes(error.status)) { config = null; reset(); }
      }
      update();
    },
    reset,
    setBusy(value) { busy = value; update(); },
    get active() { return !!recorder || opening; },
    get hasDraft() { return !!draft; },
  };
})();
