// The standard server keeps the 60 s maintenance loop. Only expedite fresh calendars.
import '@/scripts/ml-stage/server';
import {runReasoningBatch} from '@/server/modules/reasoning/integration';
import {withMlTransaction} from '@/server/modules/ml/db';

async function expedite() {
    try {
        const pending = await withMlTransaction(tx=>tx.query(`
            select 1 from ml.reasoning_episodes e join ml.consents c on
              c.user_id=e.user_id and c.scope='reasoning' and c.revision=e.consent_revision and c.granted
            where e.due_at<=now() and e.projection is null and e.attempts<5 limit 1`));
        if (pending.rowCount) await runReasoningBatch();
    } catch { console.warn('G1 refresh deferred'); }
    finally { setTimeout(expedite, 2000); }
}
void expedite();
