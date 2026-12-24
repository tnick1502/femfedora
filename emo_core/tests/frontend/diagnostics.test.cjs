const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require('node:path').join(__dirname, '../../demo/diagnostics.js'), 'utf8');

function element(tag, text, className = '') {
  return {
    tag, className, children: [], dataset: {}, style: {}, classList: {add() {}},
    append(...items) { this.children.push(...items); }, setAttribute() {},
    get textContent() { return (text ?? '') + this.children.map(c => c.textContent ?? c).join(' '); },
  };
}

function render(plan = {}, {route = 'normal', voice = false, hasPlan = true} = {}) {
  const facts = {action:'answer', request:'unclear', emotions:[], difficulties:[], focus:[], constraints:[], ...plan};
  const stage = (name, facts, reasons = []) => ({stage:name, facts, reasons, status:'completed'});
  const stages = [
    stage('state_evaluation', hasPlan ? facts : {}),
    stage('protocol_selection', {requested:'general_support', applied:route === 'urgent' ? null : 'safe_baseline'}),
    stage('context', {provider_prompt_tokens:null}),
    stage('safety_route', {route}),
    stage('jev_analysis', {input_calls:route === 'urgent' ? 0 : 2, markers:{}, action_threshold:0.7, review_threshold:0.35}),
  ];
  if (voice) stages.push(stage('voice_input', {backend:'gigaam', model:'v3', seconds:4, emotion:{status:'available', emotion:{sad:0.8, neutral:0.2}, speech_seconds:4}, emotion_gate:{reason:'substantive_speech', words:10}, emotion_provider_called:true}));
  const report = {
    trace_id:'test-trace', stages, total_ms:600,
    result:{route, origin:route === 'urgent' ? 'safety_template' : 'reactive', llm_calls:route === 'urgent' ? 0 : 2, summary_llm_calls:route === 'urgent' ? 0 : 1, jev_output_calls:route === 'urgent' ? 0 : 1},
    models:{revision:1, llm:{provider:'mock',model:'test-llm'}, jev:{provider:'mock',model:'test-jev'}},
    timings_ms:{input_analysis:100, context_control:100, generation_and_output_guard:400},
    prompt_trace:{available:false,reason:'disabled_by_operator'},
  };
  const context = vm.createContext({
    node:element, table:(headers,rows) => element('table',JSON.stringify({headers,rows})),
    signalNames:{}, window:{addEventListener() {}},
  });
  vm.runInContext(source + '\nglobalThis.renderReport = diagnostics.renderMessage;', context);
  const host = element('article');
  context.renderReport({role:'assistant',metadata:{decision_report:report}},host);
  const summary = host.children[0]?.children.find(c => c.tag === 'dl');
  const value = label => summary.children.find(row => row.children[0].textContent === label).children[1].textContent;
  return {host, value};
}

test('the response plan shows its action, request, selected focus and emotions separately', () => {
  const {value} = render({action:'practical_step', request:'practical', difficulties:['worry','sleep','overload'], focus:['worry','sleep'], emotions:['anger'], constraints:['declined_suggestion']});
  const plan = value('План');
  assert.match(plan,/помочь с действием/);
  assert.match(plan,/запрос: помочь с действием/);
  assert.match(plan,/фокус: беспокойство, сон/);
  assert.match(plan,/чувства: раздражение/);
  assert.match(plan,/учтён отказ/);
  assert.doesNotMatch(plan,/перегрузка/);
  assert.match(value('LLM'),/вызовов: 3/);
  assert.match(value('Jev'),/вызовов: 3/);
});

test('urgent reports render a template plan and zero model calls', () => {
  const {value} = render({action:'template'},{route:'urgent'});
  assert.equal(value('План'),'отвечает шаблон');
  assert.match(value('LLM'),/вызовов: 0/);
  assert.match(value('Jev'),/вызовов: 0/);
});

test('reports without a current response plan do not render a partial diagnostic view', () => {
  assert.equal(render({}, {hasPlan:false}).host.children.length,0);
});

test('voice observations render alongside the response plan', () => {
  const {host, value} = render({action:'listen',request:'listen'},{voice:true});
  assert.match(value('План'),/запрос: выслушать/);
  assert.match(host.textContent,/GigaAM/);
  assert.match(host.textContent,/Печаль/);
});

test('voice selector lists GigaAM first and reflects current server limits and model', async () => {
  const html = fs.readFileSync(require('node:path').join(__dirname, '../../demo/index.html'), 'utf8');
  const select = html.match(/<select id="voice-model">([\s\S]*?)<\/select>/)[1];
  const options = Array.from(select.matchAll(/<option value="(\w+)">([^<]+)<\/option>/g),
    ([, value, textContent]) => ({value, textContent}));
  assert.deepEqual(options.map(o => o.value), ['gigaam', 'deepgram']);
  const model = {options};
  const registry = {
    voice: {enabled:true, backend:'gigaam', backend_max_seconds:{gigaam:60, deepgram:90}},
    voice_credentials: {gigaam:true, deepgram:true}, runtime: {ai_mode:'live', llm:{}, jev:{}},
    allowed_hosts: {}, items: [], credential_refs: [],
  };
  const context = vm.createContext({
    window: {addEventListener() {}}, node: element, table() {},
    $: id => id === '#voice-model' ? model : {replaceChildren() {}, append() {}, firstElementChild:{}},
    fetch: async () => ({ok:true, json:async () => registry}),
  });
  vm.runInContext(source + '\ndiagnostics.useConsoleSession("test"); globalThis.refresh = diagnostics.refreshAdmin;', context);
  await context.refresh();
  assert.equal(model.value, 'gigaam');
  assert.match(options[0].label, /GigaAM.*до 60 с$/);
  assert.match(options[1].label, /Deepgram.*до 90 с$/);
  registry.voice.backend = 'deepgram';
  registry.voice.backend_max_seconds = {gigaam:45, deepgram:45};
  await context.refresh();
  assert.equal(model.value, 'deepgram');
  assert.ok(options.every(option => option.label === option.textContent + ' · до 45 с'));
});
