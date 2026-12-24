// Напоминание об опроснике: отдельная строка под ответом, а не часть его текста.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require('node:path').join(__dirname, '../../demo/app.js'), 'utf8');
const messageNode = source.slice(source.indexOf('function messageNode('), source.indexOf('async function loadConversations('));

function render(message) {
  const opened = [];
  const make = (text = '', className = '') => ({
    textContent: text ?? '', className, children: [], dataset: {}, classList: {add() {}},
    append(...children) { this.children.push(...children); },
  });
  const context = vm.createContext({
    node: (tag, text, cls) => make(text, cls), icon: () => make(), clock: () => '12:00', localDate: () => 'сегодня',
    richText: (text, host) => { host.textContent = text; return new Set(); },
    scaleName: code => ({PHQ9: 'PHQ-9', GAD7: 'GAD-7'})[code] || code,
    diagnostics: {renderMessage() {}}, notice() {},
    safe: fn => fn(), show: view => opened.push(view), screenings: {load: async () => opened.push('loaded')},
  });
  vm.runInContext(messageNode + '\nglobalThis.render = messageNode;', context);
  const element = context.render({role: 'assistant', origin: 'reactive', created_at: '2026-11-20T12:00:00Z', ...message}, []);
  return {element, opened, hint: element.children.find(child => child.className === 'msg__hint')};
}

test('voice history shows the whole transcript as one user message with a separate microphone label', () => {
  const content = 'Сначала я очень волновалась. Потом вышла прогуляться. Теперь мне спокойнее.';
  const {element} = render({role: 'user', origin: 'user_input', content, metadata: {voice: {backend: 'gigaam', seconds: 59.9}}});
  const [text, meta] = element.children;
  assert.equal(element.className, 'msg msg--user');
  assert.equal(element.children.length, 2);
  assert.equal(text.className, 'msg__text');
  assert.equal(text.textContent, content);
  const badge = meta.children[0];
  assert.equal(badge.className, 'msg__voice');
  assert.equal(badge.children[1].textContent, 'Голосом');
  assert.match(badge.children[2].textContent, /GigaAM/);
});

test('questionnaire hint is a separate line that opens the questionnaires section', async () => {
  const {element, hint, opened} = render({content: 'Я рядом.', metadata: {state: {screening_offer: 'GAD7', screening_attempt_id: null}}});
  assert.equal(element.children[0].textContent, 'Я рядом.');
  assert.deepEqual(hint.children.map(child => child.textContent), ['По желанию: ', 'опросник GAD-7', ' — самооценка самочувствия, не диагноз.']);
  await hint.children[1].onclick();
  assert.deepEqual(opened, ['questionnaires', 'loaded']);
});

test('a started questionnaire is offered to continue', () => {
  const {hint} = render({content: 'Я рядом.', metadata: {state: {screening_offer: 'PHQ9', screening_attempt_id: 'attempt-1'}}});
  assert.equal(hint.children[1].textContent, 'продолжить опросник PHQ-9');
});

test('no hint without an offer, on her own messages, or twice for old replies with the invitation in the text', () => {
  assert.equal(render({content: 'Я рядом.', metadata: {state: {screening_offer: null}}}).hint, undefined);
  assert.equal(render({content: 'Я рядом.', metadata: {}}).hint, undefined);
  assert.equal(render({role: 'user', content: 'Мне тревожно', metadata: {state: {screening_offer: 'GAD7'}}}).hint, undefined);
  const old = 'Я рядом.\n\nЕсли захочешь, можно пройти необязательный опросник PHQ-9 в разделе «Опросники».';
  assert.equal(render({content: old, metadata: {state: {screening_offer: 'PHQ9'}}}).hint, undefined);
  const oldCity = 'Если захочешь, можно продолжить начатый необязательный опросник City Birth Trauma Scale в разделе «Опросники».';
  assert.equal(render({content: oldCity, metadata: {state: {screening_offer: 'CITYBITS'}}}).hint, undefined);
  const informational = 'Это необязательный опросник, который помогает описать самочувствие.';
  assert.ok(render({content: informational, metadata: {state: {screening_offer: 'PHQ9'}}}).hint);
});
