// Delivery regressions: real chat handlers with a small DOM and controlled network failures.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require('node:path').join(__dirname, '../../demo/app.js'), 'utf8');
const handlers = source.slice(source.indexOf('async function deliverMessage('), source.indexOf("$('#feedback').onclick"));

function setup({refreshFails = false, duringPost, changeProfileOnRefresh = false} = {}) {
  const elements = new Map(), requests = [], errors = [], notices = [];
  let failPost = false, pending;
  const make = (text = '', className = '') => ({
    textContent: text, className, children: [], dataset: {}, value: '', hidden: false, disabled: false,
    scrollHeight: 100, scrollTop: 0,
    append(...children) { for (const child of children) { child.parent = this; this.children.push(child); } },
    querySelector() { return null; }, setAttribute() {}, focus() {},
    remove() { if (this.parent) this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; },
    replaceWith(other) { if (this.parent) { const p = this.parent; p.children.splice(p.children.indexOf(this), 1, other); other.parent = p; this.parent = null; } },
  });
  const el = key => { if (!elements.has(key)) elements.set(key, make()); return elements.get(key); };
  const result = {user_message: {id: 'user-1', content: 'Отправленный текст'}, assistant_message: {id: 'answer-1', content: 'Сохранённый ответ', origin: 'reactive'}};
  const context = vm.createContext({
    $: el, node: (tag, text, cls) => make(text, cls), phoneBook: () => [],
    messageNode: message => make(message.content, 'saved-message'), greeting: () => make('Привет'),
    voice: {active: false, hasDraft: false, setBusy() {}}, autosize() {},
    crypto: require('node:crypto').webcrypto,
    notice: text => notices.push(text),
    safe: fn => { pending = fn().catch(error => errors.push(error.message)); },
    post: async (path, payload) => {
      requests.push({path, payload});
      duringPost?.(el);
      if (failPost) throw Error('Нет связи');
      return result;
    },
    loadMessages: async () => {
      if (changeProfileOnRefresh) vm.runInContext('profileEpoch++;', context);
      if (refreshFails) throw Error('История недоступна');
    },
  });
  vm.runInContext(`let profileEpoch = 1, conversationId = 'chat-a', token = 'test', sending = false, pendingMessage = null; const coarse = false;\n${handlers}\nglobalThis.auditState = () => ({sending, pendingMessage});`, context);
  return {
    el, requests, errors, notices, result,
    set failPost(value) { failPost = value; },
    state: () => context.auditState(),
    async submit(text) { el('#message').value = text; el('#chat-form').onsubmit({preventDefault() {}}); await pending; },
  };
}

test('a failed history refresh after successful POST displays the committed reply and keeps the next draft', async () => {
  const f = setup({refreshFails: true, duringPost: el => { el('#message').value = 'Следующий черновик'; }});
  await f.submit('Отправленный текст');
  assert.equal(f.requests.length, 1);
  assert.equal(f.el('#message').value, 'Следующий черновик');
  assert.equal(f.state().pendingMessage, null);
  assert.deepEqual(f.errors, []);
  assert.deepEqual(f.el('#messages').children.map(e => e.textContent), ['Отправленный текст', 'Сохранённый ответ']);
  assert.equal(f.el('#feedback').hidden, false);
  assert.equal(f.el('#feedback').dataset.messageId, f.result.assistant_message.id);
  assert.equal(f.el('#text-send').disabled, false);
  assert.match(f.notices.at(-1), /Ответ сохранён/);
});

test('a failed POST restores the text and retries with the same idempotency key', async () => {
  const f = setup();
  f.failPost = true;
  await f.submit('Отправленный текст');
  assert.equal(f.el('#message').value, 'Отправленный текст');
  assert.equal(f.errors.length, 1);
  f.failPost = false;
  await f.submit(f.el('#message').value);
  assert.equal(f.requests[0].payload.client_message_id, f.requests[1].payload.client_message_id);
  assert.equal(f.state().pendingMessage, null);
});

test('a profile change during refresh cannot display the previous profile reply', async () => {
  const f = setup({refreshFails: true, changeProfileOnRefresh: true});
  await f.submit('Отправленный текст');
  assert.deepEqual(f.errors, []);
  assert.equal(f.el('#feedback').hidden, true);
  assert.equal(f.el('#messages').children.some(e => e.className === 'saved-message'), false);
});
