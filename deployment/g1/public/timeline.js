/* The overview is a read-only learning aid, independent of clinical timeline[]. */
(function () {
    'use strict';
    const roman = ['', 'I', 'II', 'III'];
    const date = (iso, compact = false) => new Date(iso + 'T00:00:00Z').toLocaleDateString('ru-RU', {
        day: 'numeric', month: compact ? 'short' : 'long', year: compact ? undefined : 'numeric', timeZone: 'UTC'
    }).replace(/ г\.$/, '').replace(/\.$/, '');
    const ga = n => Math.floor(n / 7) + '+' + n % 7;
    const quantity = (n, one, few, many) => n % 100 >= 11 && n % 100 <= 14 ? many :
        n % 10 === 1 ? one : n % 10 >= 2 && n % 10 <= 4 ? few : many;
    const dayLabel = n => n + ' ' + quantity(n, 'день', 'дня', 'дней');
    const weekLabel = n => n + ' ' + quantity(n, 'неделя', 'недели', 'недель');
    function span(a, b) {
        if (a === b) return date(a);
        if (a.slice(0,7) === b.slice(0,7)) return Number(a.slice(-2)) + '–' + date(b);
        return (a.slice(0,4) === b.slice(0,4) ? date(a,true) : date(a)) + ' – ' + date(b);
    }
    const add = (parent, tag, cls, text) => {
        const node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text) node.textContent = text;
        parent.append(node);
        return node;
    };
    function graphic(parent, id, cls = 'ic') {
        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('class', cls);
        svg.setAttribute('aria-hidden', 'true');
        if (id === 'valley') svg.setAttribute('viewBox','0 0 480 216');
        const use = document.createElementNS(svg.namespaceURI, 'use');
        use.setAttribute('href', '#' + id);
        svg.append(use);
        parent.append(svg);
        return svg;
    }
    function button(parent, label, cls, click) {
        const el = add(parent,'button',cls,label);
        el.type = 'button';
        el.onclick = click;
        return el;
    }
    function show(root, data, onExplain) {
        const {gaDays: today, asOf} = data;
        const {lmp, dueDate, trimester, items} = window.PregnancyPlan.build(asOf, today);
        const ranges = window.PregnancyPlan.ranges;
        if (data.clinical !== false || data.calendar !== 'preview' || data.week.label !== ga(today)) throw Error('calendar');
        const at = day => new Date(Date.parse(lmp) + 86400000 * day).toISOString().slice(0,10);
        let scope = 0, expandedPast = false;
        const opened = new Set();
        const active = items.filter(x => x.status === 'current');
        const first = active.find(i => i.id.startsWith('screen-')) || active.find(i => ['ogtt','gbs','due'].includes(i.id)) || active.at(-1);
        if (first) opened.add(first.id);
        const next = items.find(i => i.status === 'upcoming');
        const layout = add(root,'div','calendarLayout');
        const left = add(layout,'aside','summary');
        const card = add(left,'section','summaryCard panel');
        const art = add(card,'div','illustrated');
        graphic(art,'valley','scenery');
        const artCopy = add(art,'div','artCopy');
        add(artCopy,'span','pill',roman[trimester] + ' триместр');
        const body = add(card,'div','summaryBody');
        add(body,'div','eyebrow','Срок на ' + date(asOf));
        const term = add(body,'div','term');
        const w = Math.floor(today/7);
        add(term,'strong','',String(w));
        add(term,'span','', quantity(w,'неделя','недели','недель'));
        add(term,'strong','',String(today%7));
        add(term,'span','',quantity(today%7,'день','дня','дней'));
        term.setAttribute('aria-label',weekLabel(w)+' '+dayLabel(today%7));
        const dates = add(body,'dl','dates');
        for (const [label,value] of [['Последняя менструация',lmp],['Ориентир родов',dueDate]]) {
            add(dates,'dt','',label);
            add(dates,'dd','',date(value));
        }
        add(body,'p','muted small','Срок предварительный. Врач может уточнить дату по УЗИ. Клиническая проверка не проводилась.');
        if (onExplain) {
            const explain = button(body,'','secondary explain',()=>onExplain(explain));
            graphic(explain,'i-magic');
            add(explain,'span','','Пояснить ' + data.week.label + ' с DeepSeek');
        }
        if (next) {
            const jump = button(left,'','upNext',() => {
                opened.add(next.id);
                select(0);
                const row = list.querySelector('[data-id="' + next.id + '"]');
                row?.querySelector('summary').focus({preventScroll:true});
                row?.scrollIntoView({block:'center'});
            });
            const when = next.startDay - today;
            add(jump,'span','eyebrow',when===1 ? 'Завтра' : 'Через ' + dayLabel(when));
            add(jump,'strong','',next.title);
            add(jump,'span','',date(next.startDate) + ' · ' + ga(next.startDay));
            graphic(jump,'i-next');
        }
        const plan = add(layout,'section','plan panel');
        const head = add(plan,'div','planHead');
        add(head,'h2','','План по неделям');
        const back = button(head,'Сегодня','todayLink',()=>{
            if(first) opened.add(first.id);
            expandedPast = false;
            select(0);
            const el = list.querySelector('[data-id="'+first?.id+'"] summary');
            el?.focus({preventScroll:true});
            el?.scrollIntoView({block:'center'});
        });
        graphic(back,'i-calendar');
        add(plan,'p','muted small','Выберите триместр или неделю на шкале. Здесь собраны общие сроки обследований. Индивидуальный план составляет врач.');
        const modes = add(plan,'div','segments filters');
        modes.setAttribute('role','group');
        modes.setAttribute('aria-label','Период календаря');
        const tabs = [0,1,2,3].map(q=>{
            const b = button(modes,'','',()=>select(q));
            add(b,'span','',q ? roman[q] : 'Весь срок');
            if(q) add(b,'span','long','триместр');
            b.setAttribute('aria-label',q ? roman[q]+' триместр':'Весь срок');
            return b;
        });
        const strip = add(plan,'div','strip');
        const controls = add(plan,'div','rangeControls');
        const notice = add(controls,'div','rangeNotice');
        notice.setAttribute('aria-live','polite');
        const weekPick = add(controls,'select','weekPick');
        weekPick.setAttribute('aria-label','Выбрать неделю');
        weekPick.onchange = () => select(scope,weekPick.value===''?null:Number(weekPick.value));
        const list = add(plan,'div','events');
        const guide = add(plan,'details','guide');
        add(guide,'summary','','Как читать календарь');
        add(guide,'p','','Нажмите на деление шкалы или выберите неделю из списка. Золотая отметка показывает текущую неделю. Запись 18+3 означает 18 полных недель и ещё 3 дня. Прошедшая дата не говорит о выполнении или пропуске обследования.');
        add(guide,'p','','Если период занимает несколько триместров, он расположен в том, где начинается. Темы, которые продолжаются, видны и в следующем триместре. Сроки и состав обследований зависят от ситуации, их уточняют на приёме.');
        for (const [title,href] of [
            ['Нормальная беременность · КР № 288','https://cr.minzdrav.gov.ru/view-cr/288_2'],
            ['Порядок наблюдения · приказ № 747н','https://publication.pravo.gov.ru/document/0001202512300089']
        ]) {
            const a = add(guide,'a','',title);
            a.href=href; a.target='_blank'; a.rel='noopener noreferrer';
        }
        function scale(lo, hi, week) {
            strip.replaceChildren();
            weekPick.replaceChildren(new Option('Все недели',''));
            const top = add(strip,'div','scaleTop');
            const left = scope ? 'Недели ' + Math.floor(lo/7) + '–' + Math.floor(hi/7) : 'Все 42 недели';
            add(top,'span','',left);
            add(top,'span','',span(at(lo),at(hi)));
            const weekBar = add(strip,'div','weekBar');
            weekBar.setAttribute('aria-hidden','true');
            for (let d=lo;d<=hi;d+=7) {
                const state = d+6 < today ? 'elapsed' : d <= today ? 'now' : 'later';
                const tick = add(weekBar,'span',state+' part'+window.PregnancyPlan.trimesterOf(d));
                if(d>lo && d%98===0)tick.classList.add('break');
                tick.title='Неделя '+d/7+' · '+span(at(d),at(d+6));
                tick.classList.toggle('picked',week===d/7);
                tick.onclick=()=>select(scope,week===d/7?null:d/7);
                weekPick.add(new Option('Неделя '+d/7,String(d/7)));
            }
            weekPick.value=week===null?'':String(week);
            const ticks = add(strip,'div','axis');
            const labels = scope ? [lo/7,lo/7+4,lo/7+9,(hi-6)/7] : [0,7,14,21,28,35,41];
            for (const n of labels) add(ticks,'span','',String(n));
        }
        function event(parent,item,week=null) {
            const row = add(parent,'details','event '+item.status);
            row.dataset.id = item.id;
            row.open = opened.has(item.id);
            row.ontoggle = () => {
                if(!row.isConnected) return;
                if(row.open) opened.add(item.id); else opened.delete(item.id);
            };
            const line=add(row,'summary','eventHeading');
            const point=add(line,'span','point');
            point.setAttribute('aria-hidden','true');
            const when = add(line,'span','eventTime');
            const continuous = item.endDay===293;
            const days = item.startDay===item.endDay ? ga(item.startDay) :
                continuous ? 'с ' + ga(item.startDay) : ga(item.startDay)+' – '+ga(item.endDay);
            add(when,'strong','',days);
            add(when,'span','',continuous?'С '+date(item.startDate):span(item.startDate,item.endDate));
            const title = add(line,'span','eventText');
            if(week!==null && Math.floor(item.startDay/7)===week) {
                add(title,'span','currentLabel',item.startDay===item.endDay?'На выбранной неделе':'Начало периода');
            } else if(item.status==='current' && (week===null || Math.floor(today/7)===week)) {
                add(title,'span','currentLabel','Сейчас');
            }
            add(title,'strong','',item.title);
            graphic(line,'i-down');
            const detail=add(row,'div','description');
            add(detail,'p','',item.description);
            add(detail,'span','source',item.source);
        }
        function select(q,week=null) {
            scope = q;
            const [lo, hi] = scope ? ranges[q-1] : [0,293];
            tabs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===q)));
            scale(lo, hi, week);
            list.replaceChildren();
            if(week!==null){
                const start=week*7;
                const matches=items.filter(i=>i.startDay<=start+6 && i.endDay>=start);
                matches.sort((a,b)=>Number(b.startDay>=start)-Number(a.startDay>=start));
                notice.textContent=span(at(start),at(start+6));
                add(list,'h3','groupLabel',ga(start)+' – '+ga(start+6)+' · '+roman[window.PregnancyPlan.trimesterOf(start)]+' триместр');
                for(const item of matches) event(list,item,week);
                button(list,'Вернуться к периоду','plain',()=>{select(scope);weekPick.focus();});
                return;
            }
            const subset = items.filter(i => !q || i.trimester === q);
            notice.textContent = (q ? roman[q] + ' триместр' : 'Весь срок') + ' · ' + subset.length +
                ' ' + quantity(subset.length,'событие','события','событий');
            if(q) {
                const carries = items.filter(i => i.startDay<lo && i.endDay>=lo);
                if(carries.length) {
                    const carry=add(list,'details','carry');
                    add(carry,'summary','','Из предыдущего триместра · '+carries.length);
                    carries.forEach(i=>event(carry,i));
                }
            }
            const closed = subset.filter(i => i.status === 'past');
            const fold = !q && closed.length>0;
            if(fold) {
                const toggle = button(list,(expandedPast?'Свернуть':'Показать')+' прошедшие периоды · '+closed.length,
                    'fold',()=>{expandedPast=!expandedPast;select(scope);list.querySelector('.fold').focus({preventScroll:true});});
                toggle.setAttribute('aria-expanded',String(expandedPast));
                graphic(toggle,'i-down');
            }
            let last = 0;
            for(const item of subset) {
                if(fold && !expandedPast && item.status==='past')continue;
                if(!q && item.trimester!==last) {
                    add(list,'h3','groupLabel',roman[item.trimester]+' триместр');
                    last = item.trimester;
                }
                event(list,item);
            }
        }
        select(0);
    }
    window.G1Timeline = {show,graphic};
}());
