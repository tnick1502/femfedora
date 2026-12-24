// Запускается только из check.py через stdin в корне приложения, на его одноразовой БД.
const assert = require('node:assert/strict');
const db = new URL(process.env.ML_DATABASE_URL);
assert.equal(db.hostname, '127.0.0.1');
assert.equal(db.pathname, '/test_roles');
assert.equal(db.username, 'ml_runtime');
const { withMlTransaction } = require('./server/modules/ml/db.ts');
const { changeConsent, blockAndEnqueueDeletion } = require('./server/modules/ml/consent.ts');
const { activate, preview } = require('./server/modules/reasoning/episode.ts');
const { consentSnapshot } = require('./server/modules/emo/consent.ts');
const { runMlJobs, mlStatus } = require('./server/modules/ml/worker.ts');

async function check() {
    const owner = process.env.ML_SYNTHETIC_USERS;
    const call = (fn) => withMlTransaction(fn);
    const role = await call(async tx => (await tx.query('select current_user, current_database()')).rows[0]);
    assert.deepEqual(role, {current_user: 'ml_runtime', current_database: 'test_roles'});

    const {revision} = await changeConsent(owner, 'reasoning', true, null);
    const initial = await call(tx => preview(tx, owner, revision));
    assert.ok(initial.activation);
    await call(tx => activate(tx, owner, revision, initial.activation.token));
    const saved = await call(tx => preview(tx, owner, revision));
    assert.equal(saved.calendar, 'pending');
    assert.equal(saved.clinical, false);
    await changeConsent(owner, 'emo', true, null);
    const proof = await consentSnapshot(owner, 'text');
    assert.equal(proof.context.stage, 'pregnant');
    assert.equal(proof.receipts.length, 1);

    // Ни доступа к сети, ни расчёта на внешнем сервисе. Проверяем SQL самих воркеров.
    const result = await runMlJobs(async () => ({enabled:false}));
    assert.equal(result.ok, true);
    assert.ok((await mlStatus()).workers.every(w => w.failures === 0 && w.succeeded_at));
    const count = await call(async tx => (await tx.query(
        'select count(*)::int as n from ml.emo_sessions where removed_at is not null'
    )).rows[0].n);
    assert.equal(count, 0);
    await blockAndEnqueueDeletion(process.env.TEST_OTHER);
    await blockAndEnqueueDeletion(owner);
    const status = await mlStatus();
    assert.equal(status.queues.find(q => q.scope === 'reasoning').pending, 1);
    assert.equal(status.queues.find(q => q.scope === 'emo').pending, 1);
    console.log('OK: ml_runtime, actual application consent, activation, EMO proof, worker SQL and deletion');
}
check().catch(error => {
    console.error('Application runtime check failed', error.code || error.name, error.stack?.split('\n').find(l=>l.trim().startsWith('at ')));
    process.exitCode = 1;
});
