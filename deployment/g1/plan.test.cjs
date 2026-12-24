'use strict';

const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');
const { build, ranges, trimesterOf } = require('./public/plan.js');

test('Границы триместров и точные календарные даты в учебном примере', () => {
    assert.deepEqual(ranges, [[0, 97], [98, 195], [196, 293]]);
    assert.deepEqual([0, 97, 98, 195, 196, 293].map(trimesterOf), [1, 1, 2, 2, 3, 3]);
    const plan = build('2026-12-24', 108);
    assert.equal(plan.lmp, '2026-09-07');
    assert.equal(plan.dueDate, '2027-06-14');
    assert.equal(plan.trimester, 2);
    const byId = Object.fromEntries(plan.items.map(row => [row.id, row]));
    assert.equal(byId['screen-1'].status, 'past');
    assert.equal(byId['labs-2'].status, 'current');
    assert.equal(byId['screen-2'].status, 'upcoming');
    assert.equal(byId['screen-2'].startDate, '2027-01-11');
    assert.equal(byId['screen-2'].endDate, '2027-01-31');
    assert.equal(byId.due.startDate, plan.dueDate);
    assert.equal(byId.due.endDate, plan.dueDate);
    assert.equal(byId.dating.startDate, plan.lmp);
    assert.equal(byId.dating.endDate, plan.lmp);
    assert.equal(byId.booking.endDay, 69);
    assert.equal(byId.term.startDay, 259);
    assert.match(byId['screen-1'].description, /УЗИ.*PAPP-A.*β-ХГЧ/);
    assert.match(byId['screen-3'].description, /допплерография/);
    assert.match(byId.gbs.description, /влагалища и прямой кишки/);
    assert.equal(plan.items.filter(i => i.id === 'ctg').length, 1);
});

test('Каждый из 294 дней сохраняет одну шкалу дат, включая високосный день и переход года', () => {
    const asOf = day => new Date(Date.UTC(2023, 11, 1 + day)).toISOString().slice(0, 10);
    const base = build(asOf(0), 0);
    assert.equal(base.dueDate, '2024-09-06');
    assert.equal(asOf(90), '2024-02-29');
    assert.equal(new Set(base.items.map(i => i.id)).size, base.items.length);
    assert.deepEqual([1, 2, 3].map(n => base.items.filter(i => i.trimester === n).length), [4, 6, 8]);
    for (let day = 0; day <= 293; day++) {
        const plan = build(asOf(day), day);
        assert.equal(plan.lmp, base.lmp);
        assert.equal(plan.dueDate, base.dueDate);
        assert.equal(plan.trimester, day < 98 ? 1 : day < 196 ? 2 : 3);
        assert.equal(plan.items.length, base.items.length);
        for (const [index, item] of plan.items.entries()) {
            const expected = base.items[index];
            assert.ok(index === 0 || item.startDay >= plan.items[index - 1].startDay);
            assert.ok(item.startDay <= item.endDay && item.endDay <= 293);
            assert.equal(item.trimester, trimesterOf(item.startDay));
            assert.ok(item.title && item.description && item.source);
            assert.equal(item.startDate, asOf(expected.startDay));
            assert.equal(item.endDate, asOf(expected.endDay));
            assert.equal(item.status, asOf(day) < item.startDate ? 'upcoming' : asOf(day) > item.endDate ? 'past' : 'current');
        }
    }
});

test('Первый день третьего триместра ещё входит в основное окно ПГТТ', () => {
    const row = day => build('2026-12-24', day).items.find(item => item.id === 'ogtt');
    assert.equal(row(167).status, 'upcoming');
    assert.equal(row(168).status, 'current');
    assert.equal(row(196).status, 'current');
    assert.equal(row(196).trimester, 2);
    assert.equal(row(197).status, 'past');
});

test('Сверка границ с действующей спецификацией Core без зависимости браузера от YAML', () => {
    const kb = readFileSync(join(__dirname, '../../core/knowledge/timeline.yaml'), 'utf8');
    const material = kb.split('\nitems:\n')[1].split('\nconstraints:')[0];
    const byId = Object.fromEntries(build('2026-12-24', 108).items.map(i => [i.id, i]));
    const number = (id, name) => {
        const block = material.split('- id: ' + id + '\n')[1]?.split('\n- id: ')[0];
        assert.ok(block, id);
        return Number(block.split('\n    ' + name + ': ')[1]?.split('\n')[0]);
    };
    for (const [index, range] of ranges.entries()) {
        assert.ok(kb.includes('    ' + (index + 1) + ': [' + range.join(', ') + ']'));
    }
    const windows = {
        'screen-1': ['ru.t1_combined.completed', 'kr288.us_t1', 'kr288.screen_t1_bio'],
        'labs-2': ['kr288.cbc.2', 'kr288.ua.2'],
        'screen-2': ['kr288.us_t2'],
        ogtt: ['kr288.ogtt'],
        'labs-3': ['kr288.cbc.3', 'kr288.ua.3', 'kr288.hiv.3', 'kr288.hbsag.3', 'kr288.hcv.3', 'kr288.syphilis.3'],
        specialists: ['kr288.therapist.3', 'kr288.dentist.3', 'kr288.psychologist.3'],
        ctg: ['kr288.ctg'],
        'screen-3': ['kr288.us_t3'],
        gbs: ['kr288.gbs'],
    };
    for (const [item, ids] of Object.entries(windows)) {
        for (const id of ids) {
            assert.equal(byId[item].startDay, number(id, 'start_day'), id);
            assert.equal(byId[item].endDay, number(id, 'end_day'), id);
        }
    }
    for (const id of ['kr288.ua.1', 'kr288.cbc.1']) assert.equal(byId['labs-1'].endDay, number(id, 'booking_latest_day'));
    assert.equal(number('kr288.ctg', 'interval_days'), 14);
    for (const [item, id] of [
        ['movements', 'kr288.fetal_movements'], ['growth', 'kr288.fundal_height'],
        ['visit-22', 'kr288.auscultation'], ['visit-22', 'kr288.urine_protein'], ['presentation', 'kr288.presentation'],
    ]) {
        assert.equal(byId[item].startDay, number(id, 'start_day'));
        assert.equal(byId[item].endDay, ranges[2][1]);
    }
});

test('Неизвестный срок, дробные дни и невозможные даты не превращаются в календарь', () => {
    for (const day of [undefined, null, '', '0', false, -1, 23.5, 294, Infinity, NaN]) {
        assert.throws(() => build('2026-12-24', day), RangeError);
        assert.throws(() => trimesterOf(day), RangeError);
    }
    for (const day of ['2026-02-29', '2026-02-31', '2026-12-00', '2026-13-09', '2026-1-2', '2026-01-02T00:00:00Z',
        '0000-06-01', '0001-01-01', '9999-12-31', null, [], {}, new Date(), '']) {
        assert.throws(() => build(day, 108), RangeError);
    }
});

test('Браузер и CommonJS дают одинаковый ответ, предыдущий экран не меняет следующий', () => {
    const context = { window: {} };
    vm.runInNewContext(readFileSync(join(__dirname, 'public/plan.js'), 'utf8'), context);
    const browser = context.window.PregnancyPlan;
    assert.equal(browser.trimesterOf(98), 2);
    assert.ok(Object.isFrozen(browser.ranges[1]));
    const prior = browser.build('2024-03-01', 1);
    prior.items[0].title = 'Изменено';
    prior.items.pop();
    const current = browser.build('2024-03-01', 1);
    assert.equal(current.lmp, '2024-02-29');
    assert.equal(JSON.stringify(current), JSON.stringify(build('2024-03-01', 1)));
    assert.deepEqual(Object.keys(context.window), ['PregnancyPlan']);
});
