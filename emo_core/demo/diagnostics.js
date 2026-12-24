'use strict';
const diagnostics = (() => {
  let adminToken = '', registry = null, editing = null;
  const stageNames = {
    authorization:'Авторизация', persistence:'Сохранение сообщения', input_rules:'Правила на входе', voice_input:'Голос: распознавание, отбор и эмоции',
    jev_analysis:'Анализ Jev', safety_route:'Маршрут безопасности', complaints:'Наблюдения и жалобы',
    context:'Сборка контекста', state_evaluation:'Состояние и план ответа', protocol_selection:'Выбор протокола',
    llm_generation:'Генерация ответа', output_safety:'Проверка ответа', memory:'Обновление памяти',
    privacy:'Обезличивание', screening_offer:'Напоминание об опроснике'
  };
  const reasons = {
    jwt_verified:'JWT проверен', conversation_ownership_verified:'Проверен владелец беседы',
    client_message_id_new:'Новое сообщение; повторный вызов не нужен', user_message_saved:'Входящая реплика сохранена',
    urgent_bypass:'Срочная реакция до вызова моделей', external_ai_consent_missing:'Нет согласия на внешний AI',
    ai_disabled:'Внешняя обработка отключена', classifier_completed:'Классификация завершена',
    classifier_unavailable:'Классификатор недоступен; оценок нет', analysis_skipped_for_urgent:'Классификация пропущена для немедленного ответа',
    transcript_uses_text_pipeline:'Расшифровка обработана обычным конвейером чата',
    short_speech_or_transcript:'Слишком короткая речь или расшифровка: API эмоций не вызывался',
    greeting_acknowledgement_or_mic_check:'Приветствие, подтверждение или проверка микрофона: API эмоций не вызывался',
    routine_interface_or_factual_request:'Служебный или простой фактический запрос: API эмоций не вызывался',
    substantive_speech:'Содержательная речь: анализ интонации допустим', urgent_text_bypass:'Срочные признаки в тексте: анализ голоса пропущен',
    irrelevant_message_full_analysis_skipped:'Проверка релевантности Jev пропустила полную классификацию',
    no_risk_rule_triggered:'Правила риска не сработали', deterministic_urgent_rule:'Сработало детерминированное срочное правило',
    deterministic_referral_rule:'Сработало правило рекомендации специалиста',
    recurring_complaint_observations:'Повторные наблюдения жалобы; это не оценка тяжести',
    functional_impact_above_threshold:'Маркер влияния на повседневную жизнь выше порога',
    postpartum_context_present:'Учтён послеродовой контекст', approved_protocol_matched:'Подходящий протокол утверждён и применён',
    requested_protocol_not_approved_or_missing:'Протокол ещё не утверждён или отсутствует; применён safe_baseline',
    urgent_protocol_bypass:'Обычный протокол пропущен в пользу срочного шаблона', provider_called:'Провайдер вызван',
    urgent_template:'Использован срочный шаблон', limited_mode:'Использован шаблон ограниченной поддержки',
    llm_unavailable:'LLM недоступна; использован технический шаблон', output_safety_fallback:'Ответ заблокирован после повторной генерации',
    deterministic_output_rule_blocked:'Программная проверка заблокировала ответ', required_referral_missing:'В ответе нет обязательной рекомендации специалиста',
    output_classifier_unavailable:'Проверка ответа Jev недоступна; ответ не считается безопасным',
    all_output_checks_passed:'Все проверки ответа пройдены', configured_template_used:'Использован заранее заданный шаблон',
    bounded_history_and_personal_context:'Загружены ограниченная история и персональный контекст',
    user_content_is_untrusted_data:'История и память переданы как данные',
    observations_stored_without_inferred_resolution:'Наблюдения сохранены; молчание не трактуется как выздоровление',
    no_fabricated_observations:'Новые наблюдения не создавались без классификации',
    summary_refreshed_from_user_sources:'Резюме обновлено из сообщений пользователя', summary_refresh_not_due:'Обновление резюме пока не требуется',
    medical_urgent_template:'Использован шаблон срочной медицинской помощи', mental_state_urgent_template:'Использован шаблон срочной оценки психического состояния',
    outbound_text_pseudonymized:'Текст для внешних моделей обезличен; значения в отчёт не попадают', anonymization_disabled:'Обезличивание выключено',
    context_over_budget:'Контекст не помещается в окно модели; запрос не отправлен', unverified_contact_blocked:'В ответе модели был телефон или сайт не из утверждённого списка',
    standing_referral_due:'Постоянное основание для обращения: пора напомнить о специалисте',
    standing_referral_recently_made:'Специалист уже рекомендован недавно; рекомендация не повторяется в каждом ответе',
    recent_observation_needs_confirmation:'План: тема взята из недавнего наблюдения — сначала уточнить, актуальна ли она',
    screening_result_needs_confirmation:'План: тема взята из свежего результата опросника — сначала уточнить, что беспокоит сейчас',
    explicit_request_listen:'План: она просит выслушать или не давать советов',
    explicit_request_practical:'План: она просит помочь с действием',
    listening_requested_recently:'План: недавно она просила просто выслушать и с тех пор не просила совета',
    safety_signal_present:'План: есть сигнал безопасности, бытовые шаги исключены',
    medical_question:'План: медицинский вопрос — ответ в рамках правил, решение за врачом',
    information_request:'План: в реплике вопрос — сначала ответ по существу, трудность остаётся темой',
    about_other_person:'План: сообщение о другом человеке — ответ без выводов о её состоянии',
    text_task:'План: просьба поработать с текстом — его содержание ей не приписывается',
    general_question:'План: общий вопрос — ответ по существу без выводов о её состоянии',
    urgent_sign_named_not_reported:'Срочный признак назван как тема разговора; жалобы на него анализ не нашёл — к ответу добавлена условная фраза о срочной помощи',
    named_urgent_sign_unconfirmed:'Срочный признак назван, но подтвердить, что это разговор, а не жалоба, было некому — срочный маршрут',
    hint_shown_beside_reply:'Об опроснике напомнено отдельной строкой под ответом', no_relevant_hint:'Повода напоминать об опроснике нет',
    loss_context:'План: контекст утраты — выслушать, без занятий и планов',
    several_difficulties_no_priority:'План: несколько разных трудностей — один вопрос, что сейчас тяжелее',
    difficulty_without_request:'План: трудность описана, запрос не назван — поддержка, шаг только как вариант',
    emotion_without_topic:'План: чувство названо без обстоятельств — уточнить, если неясно из разговора',
    unclear_situation:'План: ситуация неясна — одно уточнение',
    no_support_signal:'План: признаков трудности в реплике нет — обычный ответ',
    analysis_skipped_as_irrelevant:'План: полный анализ пропущен — обычный ответ без выводов о чувствах',
    urgent_route:'План не строится: срочный маршрут, отвечает шаблон', analysis_unavailable:'План не строится: анализ недоступен, отвечает шаблон',
    'specialist:safety_route':'Основание: маршрут безопасности', 'specialist:persistent_complaint':'Основание: жалоба повторяется в разные дни не менее двух недель',
    'specialist:functional_impact':'Основание: состояние мешает повседневной жизни',
    'specialist:persistent_maternal_estrangement':'Основание: устойчивое ощущение несостоятельности как матери или отчуждения от ребёнка'
  };
  const routeNames = {normal:'обычный маршрут', recommend_professional:'рекомендован специалист', urgent:'срочный маршрут'};
  const statuses = {passed:'Пройдено', completed:'Выполнено', skipped:'Пропущено', unavailable:'Недоступно', ok:'В пределах окна', compressed:'Сжато', over_budget:'Превышение окна', applied:'Применено', disabled:'Выключено',
    failed:'Ошибка', blocked:'Заблокировано', updated:'Обновлено', unchanged:'Без изменений', offered:'Предложено', available:'Доступно', not_configured:'Не настроено', consent_missing:'Нет согласия на аудио', skipped_safety:'Пропущено по безопасности', insufficient_speech:'Недостаточно речи', multiple_speakers:'Несколько говорящих'};
  const protocolNames = {general_support:'Общая поддержка', anxiety_support:'Поддержка при тревоге', low_mood_support:'Поддержка при сниженном настроении', overload_support:'Поддержка при перегрузке', social_support:'Социальная поддержка', safe_baseline:'Базовая безопасная инструкция'};
  const planActions = {template:'отвечает шаблон', answer:'обычный ответ', listen:'выслушать', clarify:'уточнить', support:'поддержать, шаг — как вариант', practical_step:'помочь с действием'};
  const planDifficulties = {worry:'беспокойство', low_mood:'сниженное настроение', sleep:'сон', overload:'перегрузка', isolation:'одиночество', relationship:'отношения', self_blame:'самообвинение'};
  const planEmotions = {fear:'страх или тревога', sadness:'печаль', anger:'раздражение', guilt_shame:'вина или стыд', joy_relief:'радость или облегчение'};
  const planRequests = {listen:'выслушать', practical:'помочь с действием', information:'ответить на вопрос'};
  // Действие L4, выбранный фокус L2, чувства L1 и запрос текущего плана ответа.
  function planText(p) {
    const list = (values, labels) => values.map(v => labels[v] || v).join(', ');
    return [planActions[p.action], p.request !== 'unclear' && `запрос: ${planRequests[p.request]}`,
      p.focus.length ? `фокус: ${list(p.focus, planDifficulties)}` : p.difficulties.length && `темы: ${list(p.difficulties, planDifficulties)}`,
      p.emotions.length && `чувства: ${list(p.emotions, planEmotions)}`,
      p.constraints.includes('declined_suggestion') && 'учтён отказ от предложенного'].filter(Boolean).join(' · ');
  }
  function reasonText(value) {
    if (reasons[value]) return reasons[value];
    if (value.startsWith('voice_cue_needs_confirmation:')) return 'По текущей интонации в промпт добавлено бережное уточнение; чувства не считаются установленным фактом';
    const screening = /^specialist:screening_(followup|safety_item):(\w+)$/.exec(value);
    if (screening) return screening[1] === 'followup'
      ? `Основание: результат ${screening[2]} на уровне порога направления (самооценка, не диагноз)`
      : `Основание: отмечен пункт безопасности в ${screening[2]}`;
    const marker = /^(\w+):above_(action|review)_threshold$/.exec(value);
    if (marker) return `Маркер ${marker[1]} выше порога ${marker[2] === 'action' ? 'действия' : 'проверки'}`;
    return value;
  }
  const stageTone = {passed:'ok', completed:'ok', applied:'ok', updated:'ok', offered:'ok', ok:'ok', compressed:'ok',
    failed:'bad', blocked:'bad', unavailable:'bad', over_budget:'bad'};
  const originNames = {reactive:'сгенерирован моделью', safety_template:'заготовленный шаблон', proactive:'инициативное сообщение'};
  const emotionNames = {sad:'Печаль', angry:'Раздражение', happy:'Радость', neutral:'Нейтрально'};
  const ms = value => value >= 1000 ? `${(value / 1000).toFixed(1)} с` : `${Math.round(value)} мс`;
  const stageOf = (report, name) => report.stages.find(s => s.stage === name);
  function fact(list, label, ...values) {
    const row = node('div'), value = node('dd'); value.append(...values.filter(v => v != null && v !== ''));
    row.append(node('dt', label), value); list.append(row);
  }
  function block(title, note, tone) {
    const root = node('details', undefined, 'report-block'), summary = node('summary');
    summary.append(node('span', title, 'report-block__title'));
    if (note) summary.append(node('span', note, 'report-block__note' + (tone ? ' report-block__note--' + tone : '')));
    root.append(summary); return root;
  }
  function copyButton(label, text, done) {
    const button = node('button', label, 'link'); button.type = 'button';
    button.onclick = () => safe(() => copyText(typeof text === 'function' ? text() : text, done)); return button;
  }
  function scoreBar(label, value) {
    const row = node('div', undefined, 'meter meter--score'), bar = node('span', undefined, 'meter__bar'), fill = node('span', undefined, 'meter__fill');
    fill.style.width = Math.max(0, Math.min(1, value)) * 100 + '%'; bar.append(fill);
    row.append(node('span', label, 'meter__label'), bar, node('span', Number(value).toFixed(2), 'meter__value')); return row;
  }
  function renderMessage(message, host) {
    if (message.role !== 'assistant') return;
    const report = message.metadata?.decision_report;
    const state = report && stageOf(report, 'state_evaluation');
    if (!state?.facts.action) return;
    const root = node('details', undefined, 'decision-report dev-only');
    root.dataset.traceId = report.trace_id;
    const result = report.result, route = result.route, voiceStage = stageOf(report, 'voice_input');
    const voiceMs = voiceStage?.facts.timings_ms ? Object.values(voiceStage.facts.timings_ms).reduce((a, b) => a + b, 0) : null;
    const troubled = report.stages.filter(s => stageTone[s.status] === 'bad');
    const summary = node('summary');
    // Заголовок читается одной строкой: название слева, время справа. Отметки, требующие
    // внимания (специалист, срочный маршрут, сбой), на телефоне уходят на вторую строку.
    const flags = node('span', undefined, 'report-flags');
    flags.append(node('span', routeNames[route] || route, 'route route--' + route));
    if (troubled.length) flags.append(node('span', 'есть сбой', 'route route--urgent'));
    summary.append(node('span', 'Как принят ответ', 'report-title'), flags);
    summary.append(node('span', voiceMs == null ? ms(report.total_ms) : `чат ${ms(report.total_ms)} · голос ${ms(voiceMs)}`, 'report-time'));
    root.append(summary);

    // Главное — одним взглядом; подробности ниже раскрываются по разделам.
    const facts = node('dl', undefined, 'report-facts'), protocol = stageOf(report, 'protocol_selection'), usage = stageOf(report, 'context').facts;
    fact(facts, 'Ответ', (originNames[result.origin] || result.origin) + (result.fallback ? ` — ${reasonText(result.fallback).toLowerCase()}` : '') + ` · ${routeNames[route] || route}`);
    const requested = protocolNames[protocol.facts.requested] || protocol.facts.requested, applied = protocolNames[protocol.facts.applied] || protocol.facts.applied || 'срочный шаблон';
    fact(facts, 'Протокол', requested === applied ? applied : `${applied} · вместо «${requested}»`);
    fact(facts, 'План', planText(state.facts));
    for (const kind of ['llm', 'jev']) {
      const m = report.models[kind];
      const calls = kind === 'llm' ? result.llm_calls + result.summary_llm_calls : stageOf(report, 'jev_analysis').facts.input_calls + result.jev_output_calls;
      fact(facts, kind === 'llm' ? 'LLM' : 'Jev', `${m.model || 'отключена'} · ${m.provider} · вызовов: ${calls}`);
    }
    if (usage.provider_prompt_tokens != null) fact(facts, 'Токены', `${usage.provider_prompt_tokens} вход · ${usage.provider_completion_tokens ?? '?'} выход${usage.provider_usage_complete ? '' : ' · учтены не все вызовы'}`);
    const t = report.timings_ms;
    fact(facts, 'Время', `всего ${ms(report.total_ms)}: анализ ${ms(t.input_analysis)} · контекст ${ms(t.context_control)} · генерация ${ms(t.generation_and_output_guard)}`);
    fact(facts, 'Trace', node('code', report.trace_id.slice(0, 8)), ` · ревизия моделей ${report.models.revision} · `, copyButton('скопировать ID', report.trace_id, 'Trace ID скопирован.'));
    root.append(facts);

    const why = node('ul', undefined, 'report-why');
    for (const reason of [...state.reasons, ...protocol.reasons, ...stageOf(report, 'safety_route').reasons]) why.append(node('li', reasonText(reason)));
    if (why.children.length) root.append(node('h4', 'Почему такой ответ'), why);

    renderVoice(voiceStage, root);
    renderPrompt(message, report, root);
    renderJev(stageOf(report, 'jev_analysis'), root);

    const stages = block('Этапы обработки', troubled.length ? `${report.stages.length} · сбой: ${troubled.map(s => (stageNames[s.stage] || s.stage).toLowerCase()).join(', ')}` : String(report.stages.length), troubled.length ? 'bad' : '');
    const timeline = node('ol', undefined, 'decision-timeline');
    for (const stage of report.stages) {
      const item = node('li'), head = node('div', undefined, 'stage-head'); item.dataset.tone = stageTone[stage.status] || 'idle';
      head.append(node('strong', stageNames[stage.stage] || stage.stage), node('span', (statuses[stage.status] || stage.status).toLowerCase(), 'stage-status'));
      if (stage.elapsed_ms != null) head.append(node('span', ms(stage.elapsed_ms), 'stage-time'));
      item.append(head, node('p', stage.reasons.map(reasonText).join('. ') || 'Проверка завершена.'));
      if (Object.keys(stage.facts || {}).length) { const data = node('details'); data.append(node('summary', 'Данные этапа'), node('pre', JSON.stringify(stage.facts, null, 2))); item.append(data); }
      timeline.append(item);
    }
    stages.append(node('p', 'Время справа — от начала обработки до завершения этапа.', 'hint'), timeline);
    const raw = block('Полный JSON-отчёт', `${Math.max(1, Math.round(JSON.stringify(report).length / 1024))} КБ`);
    raw.append(copyButton('Скопировать JSON', () => JSON.stringify(report, null, 2), 'JSON-отчёт скопирован.'), node('pre', JSON.stringify(report, null, 2)));
    root.append(stages, raw); host.append(root);
  }
  function renderVoice(stage, host) {
    if (!stage) return;
    const v = stage.facts, emotion = v.emotion || {}, gate = v.emotion_gate, scores = emotion.emotion && Object.entries(emotion.emotion).sort((a, b) => b[1] - a[1]);
    const engine = v.backend === 'gigaam' ? 'GigaAM' : v.backend === 'deepgram' ? 'Deepgram' : v.backend;
    const gist = scores ? `${(emotionNames[scores[0][0]] || scores[0][0]).toLowerCase()} ${Number(scores[0][1]).toFixed(2)}` : (statuses[emotion.status] || emotion.status || 'нет данных').toLowerCase();
    const root = block('Голос', `${engine} · ${v.seconds} с · интонация: ${gist}`, emotion.status === 'unavailable' ? 'bad' : '');
    const facts = node('dl', undefined, 'report-facts');
    fact(facts, 'Речь', `${engine} (${v.model}), запись ${v.seconds} с`);
    if (gate) fact(facts, 'Отбор', `${reasonText(gate.reason)}. Слов: ${gate.words}`);
    fact(facts, 'Интонация', `${statuses[emotion.status] || emotion.status} · Behavioral Signals ${v.emotion_provider_called ? 'вызван' : 'не вызывался'}`);
    if (v.timings_ms) fact(facts, 'Время', `декодирование ${ms(v.timings_ms.decode_ms)} · расшифровка ${ms(v.timings_ms.transcription_ms)}${v.emotion_provider_called ? ` · интонация ${ms(v.timings_ms.emotion_ms)}` : ''}`);
    root.append(facts);
    if (scores) {
      const bars = node('div', undefined, 'meters'); for (const [key, value] of scores) bars.append(scoreBar(emotionNames[key] || key, value));
      root.append(bars, node('p', `Оценки Behavioral Signals ${emotion.model || ''} по ${emotion.speech_seconds} с речи; «раздражение» включает напряжение в голосе. Это предположение об интонации, а не симптом и не вероятность заболевания.`, 'hint'));
    }
    host.append(root);
  }
  function renderJev(jev, host) {
    if (!jev) return;
    const markers = Object.entries(jev.facts.markers || {}).sort((a, b) => b[1] - a[1]), threshold = jev.facts.action_threshold;
    const high = markers.filter(([, value]) => value >= threshold).map(([key]) => (signalNames[key] || key).toLowerCase());
    const note = jev.status !== 'completed' ? (statuses[jev.status] || jev.status).toLowerCase() : high.length ? `выше порога: ${high.join(', ')}` : 'нет маркеров выше порога';
    const root = block('Анализ Jev', note, stageTone[jev.status] === 'bad' ? 'bad' : '');
    root.append(node('p', `${statuses[jev.status] || jev.status}. ${jev.reasons.map(reasonText).join('. ')}`));
    if (markers.length) {
      // Нулевые оценки на телефоне только удлиняют таблицу; полный список остаётся в данных этапа.
      const shown = markers.filter(([, value]) => value >= 0.005), hidden = markers.length - shown.length;
      root.append(node('p', `Намерение: ${jev.facts.intent}. Порог действия: ${threshold}; порог проверки: ${jev.facts.review_threshold}. Значения — оценки маркеров текста, не вероятность заболевания.`, 'hint'));
      if (shown.length) root.append(table(['Маркер', 'Значение', 'Выше порога'], shown.map(([k, v]) => [signalNames[k] || k, Number(v).toFixed(3), v >= threshold ? 'Да' : 'Нет'])));
      if (hidden) root.append(node('p', `${shown.length ? 'Ещё' : 'Все'} ${hidden} маркеров — 0.00; полный список в данных этапа «Анализ Jev».`, 'hint'));
    }
    host.append(root);
  }
  function renderPrompt(message, report, host) {
    const trace = report.prompt_trace;
    if (!trace?.available) {
      const root = block('Промпт и контекст', 'снимок не сохранён');
      root.append(node('p', trace.reason === 'disabled_by_operator' ? 'Сохранение полного промпта отключено оператором.' : trace.reason ? 'Снимок превысил допустимый размер; его содержимое не сохранялось.' : 'Снимок промпта для этого ответа недоступен.', 'hint'));
      host.append(root); return;
    }
    const viewer = block('Промпт и контекст', `запросов: ${trace.requests} · ${Math.max(1, Math.round(trace.raw_bytes / 1024))} КБ`), body = node('div');
    viewer.classList.add('prompt-view'); viewer.append(body); host.append(viewer);
    let loading = false, loaded = false;
    viewer.ontoggle = async () => {
      if (!viewer.open || loading || loaded) return;
      loading = true; body.replaceChildren(node('p', 'Загружаем сохранённый снимок…', 'hint'));
      const epoch = profileEpoch;
      try {
        const data = await api(`/conversations/${message.conversation_id}/messages/${message.id}/prompt`);
        if (epoch !== profileEpoch || !viewer.isConnected) return;
        loaded = true; body.replaceChildren();
        body.append(node('p', data.mode === 'live' ? 'Сохранены инструкции и сообщения после обработки контекста и обезличивания, в виде, переданном провайдеру.' : 'Режим mock/disabled: внешнего запроса нет. Ниже сохранены инструкции и входы локального провайдера.', 'hint'));
        if (!data.requests.some(r => r.purpose === 'answer' || r.purpose === 'answer_repair')) body.append(node('p', 'Промпт общения был подготовлен, но LLM для ответа не вызывалась.'));
        const system = node('div', undefined, 'prompt-part'), head = node('div', undefined, 'prompt-part__head');
        head.append(node('strong', 'Системный промпт'), copyButton('скопировать', data.selected_system_prompt, 'Системный промпт скопирован.'));
        system.append(head, node('pre', data.selected_system_prompt)); body.append(system);
        const titles = {answer: 'Запрос ответа', answer_repair: 'Повтор после выходной проверки', history_summary: 'Сжатие истории'};
        for (const request of data.requests) {
          const tokens = request.usage ? ` · ${request.usage.prompt_tokens ?? '?'} вход / ${request.usage.completion_tokens ?? '?'} выход` : '';
          const row = block(titles[request.purpose] || request.purpose, `сообщений: ${request.messages.length}${tokens}`);
          row.append(copyButton('Скопировать как JSON', () => JSON.stringify(request.messages, null, 2), 'Сообщения запроса скопированы.'));
          for (const item of request.messages) { const part = node('div', undefined, 'prompt-part'); part.append(node('span', item.role, 'tag'), node('pre', item.content)); row.append(part); }
          body.append(row);
        }
      } catch (error) { if (epoch === profileEpoch && viewer.isConnected) body.replaceChildren(node('p', error.message, 'hint')); }
      finally { loading = false; }
    };
  }
  async function showModels() {
    if (!token) return;
    const data = await api('/models');
    const box = $('#active-models'); box.replaceChildren();
    box.append(node('span', `Режим ${data.ai_mode}, ревизия ${data.revision}`, 'models-strip__label'));
    for (const kind of ['llm','jev']) { const tag = node('span', `${kind.toUpperCase()}: ${data[kind].model || 'отключена'}`, 'tag'); tag.title = `Провайдер: ${data[kind].provider}. Модели общие для всех профилей.`; box.append(tag); }
    $('#mode').textContent = data.ai_mode === 'mock' ? 'Режим: шаблонная модель' : data.ai_mode === 'disabled' ? 'Режим: AI отключён' : 'Режим: внешние модели';
    $('#model-hint').textContent = data.ai_mode === 'mock' ? 'Включены детерминированные mock-модели. Реальные вызовы Jev/LLM не выполняются. Отчёт обработки доступен под ответом.' : data.ai_mode === 'disabled' ? 'AI отключён. Используются ограниченные шаблоны; классификация не выполняется.' : 'Модели общие для всех профилей. Фактические вызовы и проверки указаны в отчёте под каждым новым ответом.';
  }
  async function adminApi(path, options={}) {
    const requestToken=adminToken;
    let response, data = null;
    try { response = await fetch('/api/v1/emo'+path,{...options,headers:{'X-Admin-Token':adminToken,...(options.body?{'Content-Type':'application/json'}:{})}}); }
    catch { throw Error('Нет связи с сервером. Проверь интернет и попробуй ещё раз.'); }
    try { data = await response.json(); } catch { data = null; }
    if(requestToken!==adminToken)throw Error('Админская сессия изменилась.');
    if (!response.ok || data === null) throw Error(errorText(response.status, data?.detail));
    return data;
  }
  function clearEditor() {
    editing = null; const form = $('#model-form'); form.reset();
    form.elements.kind.disabled=false; $('#model-form-title').textContent='Добавить модель';
    $('#model-keep-option').hidden=true; $('#model-secret-source').value='env'; updateCredentialFields();
  }
  function updateCredentialFields() {
    const source=$('#model-secret-source').value;
    $('#credential-ref-label').hidden=source!=='env'; $('#api-key-label').hidden=source!=='inline';
    $('#model-api-key').required=source==='inline'; $('#model-credential-ref').required=source==='env';
    if(source!=='inline')$('#model-api-key').value='';
  }
  function editProfile(profile) {
    editing=profile.id; const form=$('#model-form');
    for (const field of ['kind','name','model','base_url','timeout_seconds'])form.elements[field].value=profile[field];
    form.elements.kind.disabled=true; $('#model-api-key').value=''; $('#model-form-title').textContent='Изменить модель';
    $('#model-keep-option').hidden=false; $('#model-secret-source').value='keep'; updateCredentialFields();
    $('#model-form').scrollIntoView({behavior:'smooth',block:'start'});
  }
  async function setRuntime(changes) {
    if(!registry)throw Error('Обновите список моделей.');
    await adminApi('/admin/model-runtime',{method:'PATCH',body:JSON.stringify({...changes,expected_revision:registry.runtime.revision})});
    await refreshAdmin(); if(token){await showModels();await voice.refresh();}
    notice('Общие настройки применены. Новые сообщения всех пользователей используют эту конфигурацию.');
  }
  async function refreshAdmin() {
    if(!adminToken)return;
    registry=await adminApi('/admin/models');
    $('#admin-panel').hidden=false; $('#admin-login-state').textContent='Администратор авторизован'; $('#admin-login-form').hidden=true;
    $('#runtime-mode').value=registry.runtime.ai_mode;
    $('#voice-global-enabled').checked=registry.voice.enabled;
    $('#voice-model').value=registry.voice.backend;
    const live = registry.runtime.ai_mode === 'live', keys = registry.voice_credentials;
    // Готовность считается независимо от общего выключателя: видно, что заработает после включения.
    const ready = {deepgram: keys.deepgram && live, gigaam: keys.gigaam};
    const lines = [
      ['GigaAM', ready.gigaam, ready.gigaam ? 'веса модели установлены' : 'веса не найдены — выполни emo-voice-model на сервере'],
      ['Deepgram', ready.deepgram, !keys.deepgram ? 'нет ключа DEEPGRAM_API_KEY' : live ? 'ключ задан, режим Live' : 'ключ задан, но внешние вызовы идут только в режиме Live'],
      ['Behavioral Signals', keys.behavioral_signals && live, !keys.behavioral_signals ? 'нужны ключ и числовой Client ID' : live ? 'ключ и Client ID заданы' : 'настроен, но работает только в режиме Live'],
    ];
    $('#voice-provider-status').replaceChildren(...lines.map(([name, ok, text]) => { const li = node('li'); li.dataset.tone = ok ? 'ok' : 'idle'; li.append(node('strong', name), node('span', text)); return li; }));
    for (const option of $('#voice-model').options) {
      option.label = `${option.textContent} · до ${registry.voice.backend_max_seconds[option.value]} с`;
      option.disabled = !ready[option.value] && option.value !== registry.voice.backend;
    }
    $('#runtime-description').textContent=registry.runtime.configuration_error || `Ревизия ${registry.runtime.revision}. Общая LLM: ${registry.runtime.llm.model||'отключена'}; общий Jev: ${registry.runtime.jev.model||'отключён'}.`;
    $('#model-hosts').textContent=`Разрешённые hosts из .env: LLM — ${registry.allowed_hosts.llm||'не заданы'}; Jev — ${registry.allowed_hosts.jev||'не заданы'}.`;
    const refs=$('#model-credential-ref'); refs.replaceChildren(node('option','Выберите ключ из .env')); refs.firstElementChild.value='';
    for(const ref of registry.credential_refs){const option=node('option',`${ref.name}${ref.configured?'':' · не заполнен'}`);option.value=ref.name;option.disabled=!ref.configured;refs.append(option);}
    $('#key-encryption-note').textContent=registry.key_encryption_configured?'Ключи из панели шифруются на сервере. При редактировании прежний ключ не показывается.':'Для ввода ключа в панели сначала задайте MODEL_SECRETS_KEY в .env. Можно использовать ссылку на env-ключ.';
    const list=$('#model-profiles'); list.replaceChildren();
    if(!registry.items.length)list.append(node('p','Профилей пока нет. Сейчас используются настройки .env.'));
    for(const profile of registry.items){
      const card=node('div',undefined,'model-profile card'); card.append(node('h4',`${profile.name} (${profile.kind.toUpperCase()})`),node('code',profile.model),node('p',profile.base_url),node('span',profile.active?'Активный профиль':'Сохранённый профиль','tag'),node('p',`Ключ: ${profile.key_source==='env'?'ссылка '+profile.credential_ref:'сохранён зашифрованно'}. Таймаут: ${profile.timeout_seconds} с.`,'hint'));
      const edit=node('button','Редактировать','secondary');edit.type='button';edit.onclick=()=>editProfile(profile);
      const activate=node('button',`Выбрать для всех как ${profile.kind.toUpperCase()}`);activate.type='button';activate.disabled=profile.active;activate.onclick=()=>safe(()=>setRuntime({[profile.kind+'_profile_id']:profile.id}));
      const controls=node('div',undefined,'model-controls');controls.append(edit,activate);card.append(controls);list.append(card);
    }
    const events=await adminApi('/admin/model-events?limit=20');
    $('#model-events').replaceChildren(table(['Ревизия','Когда','Изменение','Поля'],events.items.map(e=>[e.revision,localDate(e.created_at),e.action,e.metadata.fields.join(', ')])));
  }
  function bind() {
    $('#admin-login-form').onsubmit=e=>{e.preventDefault();safe(async()=>{adminToken=$('#admin-token').value;$('#admin-token').value='';try{await refreshAdmin();notice('Доступ администратора подтверждён.');}catch(error){adminToken='';$('#admin-panel').hidden=true;$('#admin-login-form').hidden=false;$('#admin-login-state').textContent='Доступ не подтверждён';throw error;}});};
    $('#admin-logout').onclick=()=>{adminToken='';registry=null;clearEditor();$('#admin-panel').hidden=true;$('#admin-login-form').hidden=false;$('#admin-login-state').textContent='Вход не выполнен';notice('Админский токен удалён из памяти страницы.');};
    $('#model-secret-source').onchange=updateCredentialFields;
    $('#cancel-model-edit').onclick=clearEditor;
    $('#model-form').onsubmit=e=>{e.preventDefault();safe(async()=>{
      const wasActive=editing && registry.items.some(p=>p.id===editing && p.active);
      const f=e.target;const body={name:f.elements.name.value.trim(),model:f.elements.model.value.trim(),base_url:f.elements.base_url.value.trim(),timeout_seconds:+f.elements.timeout_seconds.value};
      if(!editing)body.kind=f.elements.kind.value;
      const source=$('#model-secret-source').value;
      if(source==='env')body.credential_ref=$('#model-credential-ref').value;
      if(source==='inline')body.api_key=$('#model-api-key').value.trim();
      $('#model-api-key').value='';
      await adminApi('/admin/models'+(editing?'/'+editing:''),{method:editing?'PATCH':'POST',body:JSON.stringify(body)});
      clearEditor();await refreshAdmin();if(token)await showModels();notice(wasActive?'Активный профиль изменён для всех пользователей; новые сообщения используют обновление.':'Профиль сохранён. Выберите его для всех, чтобы применить.');
    });};
    $('#runtime-form').onsubmit=e=>{e.preventDefault();safe(()=>setRuntime({ai_mode:$('#runtime-mode').value}));};
    $('#voice-runtime-form').onsubmit=e=>{e.preventDefault();safe(()=>setRuntime({voice_enabled:$('#voice-global-enabled').checked,voice_backend:$('#voice-model').value}));};
    $('#reset-model-profiles').onclick=()=>safe(()=>setRuntime({llm_profile_id:null,jev_profile_id:null}));
    $('#refresh-models').onclick=()=>safe(refreshAdmin);
    clearEditor();
  }
  window.addEventListener('DOMContentLoaded',bind);
  function useConsoleSession(value){adminToken=value;$('#admin-login-form').hidden=!!value;if(!value){registry=null;$('#admin-panel').hidden=true;}}
  return {renderMessage,showModels,refreshAdmin,useConsoleSession};
})();
