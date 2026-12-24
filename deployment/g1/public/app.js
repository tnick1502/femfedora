'use strict';
const byId=id=>document.getElementById(id);
const view=byId('stage'), permission=byId('permission'), form=byId('signin'), error=byId('error');
const modal=byId('dialog'), body=byId('modalBody');
const {graphic}=window.G1Timeline;
let session=JSON.parse(sessionStorage.getItem('g1')||'null');
let epoch=0, timer, expiry, consent, activeScale, rendered, singleUse=false, modalVersion=0;
const format=day=>new Date(day).toLocaleDateString('ru-RU',{day:'numeric',month:'long',year:'numeric',timeZone:'Europe/Moscow'});
const outdated=Symbol();
const node=(tag,text='',cls='',parent=view)=>{
    const el=document.createElement(tag);el.className=cls;el.textContent=text;parent.append(el);return el;
};
function action(parent,label,fn,cls='main'){
    const button=node('button',label,cls,parent);
    button.type='button';
    button.onclick=()=>run(fn,button);
    return button;
}
function closeModal(){
    modalVersion++;
    body.replaceChildren();
    byId('dialogError').hidden=true;
    modal.close();
}
function showModal(title){
    modalVersion++;
    byId('modalHeading').textContent=title;
    body.replaceChildren();
    byId('dialogError').hidden=true;
    if(!modal.open)modal.showModal();
    return modalVersion;
}
function clear(){
    epoch++;clearTimeout(timer);activeScale=null;rendered=null;
    view.replaceChildren();permission.replaceChildren();
    closeModal();error.hidden=true;
}
function reset(){
    clear();clearTimeout(expiry);sessionStorage.removeItem('g1');session=null;consent=null;
    byId('welcome').hidden=false;
    for(const id of ['desk','profiles','exit','access'])byId(id).hidden=true;
    form.elements.password.value='';
    byId('signinError').hidden=true;
}
async function request(path,data,method=data?'POST':'GET'){
    const version=epoch;
    const headers={'Content-Type':'application/json'};
    if(session){
        headers.Authorization='Bearer '+session.accessToken;
        headers['X-ML-Expected-User']=session.userId;
    }
    let response,result;
    try{
        response=await fetch('api/'+path,{method,headers,cache:'no-store',credentials:'omit',
            redirect:'error',body:data?JSON.stringify(data):undefined,signal:AbortSignal.timeout(32000)});
        result=await response.json();
    }finally{if(epoch!==version)throw outdated;}
    if(!response.ok){
        if(response.status===401)reset();
        if(response.status===403 || response.status===409)clear();
        const problem=new Error('request');problem.status=response.status;throw problem;
    }
    return result;
}
async function run(fn,button){
    if(button)button.disabled=true;
    for(const el of [error,byId('signinError'),byId('dialogError')])el.hidden=true;
    try{await fn();}
    catch(e){
        if(e===outdated)return;
        const el=!session?byId('signinError'):modal.open?byId('dialogError'):error;
        el.textContent=({401:'Проверьте данные для входа. Одноразовый код работает только один раз.',
          403:'Проверьте разрешение на использование демо.',409:'Состояние изменилось. Обновите данные.',
          429:'Слишком много попыток. Подождите минуту.',502:'Пояснение временно недоступно.'})[e.status]
          ||'Сервер не подтвердил действие. Проверьте сохранённые данные.';
        if(el===error)action(el,'Обновить',load,'plain');
        el.hidden=false;
        if(el===error)el.scrollIntoView({block:'nearest'});
    }finally{if(button)button.disabled=false;}
}
function setup(s){
    clear();session=s;
    if(!s || s.expires<=Date.now())return reset();
    sessionStorage.setItem('g1',JSON.stringify(s));clearTimeout(expiry);expiry=setTimeout(reset,s.expires-Date.now());
    byId('welcome').hidden=true;byId('exit').hidden=byId('profiles').hidden=byId('desk').hidden=false;
    byId('access').hidden=!s.owner;
    byId('scenario').value=s.scenario;byId('pairs').hidden=!s.operator;
    for(const id of ['anya','katya'])byId(id).setAttribute('aria-pressed',String(s.profile===id));
    const anya=s.profile==='anya';
    byId('module').textContent=anya?'Аня · Предварительный расчёт':'Катя · EMO в режиме mock';
    byId('title').textContent=anya?'Календарь беременности':'Шкалы самочувствия';
    return load();
}
async function change(profile,scenario){
    if(profile===session.profile && scenario===session.scenario)return;
    clear();consent=null;
    const controls=['anya','katya','scenario','exit','access'].map(byId);
    controls.forEach(e=>e.disabled=true);
    try{await setup(await request('switch',{profile,scenario}));}
    catch(e){reset();throw e;}
    finally{controls.forEach(e=>e.disabled=false);}
}
async function grant(granted){
    const saved=consent;clear();
    await request('ml/consent',{scope:saved.scope,expectedRevision:saved.revision,granted},'PUT');
    await load();
}
function promptCard(title,description){
    view.replaceChildren();
    const card=node('article','','prompt panel');
    const art=node('div','','sceneWrap',card);
    graphic(art,'valley','scenery');
    const pane=node('div','','promptBody',card);
    node('h2',title,'',pane);
    node('p',description,'muted',pane);
    return pane;
}
function actions(){
    permission.replaceChildren();
    action(permission,'Отозвать разрешение',()=>grant(false),'plain');
}
function delayed(fn,ms=20000){
    clearTimeout(timer);
    timer=setTimeout(()=>run(async()=>{
        try{await fn();}
        catch(e){if(e!==outdated && session)clear();throw e;}
    }),ms);
}
async function load(){
    clear();
    const anya=session.profile==='anya';
    [consent]=(await request('ml/consent')).consents;
    if(!consent.granted){
        const pane=promptCard(anya?'План по неделям':'Опросники Кати',anya?
            'Разрешите использовать дату из учебного профиля Ани. После её подтверждения откроются срок и общий план на три триместра.':
            'Катя планирует беременность. Разрешите сохранять её учебные ответы и рассчитывать баллы. После отзыва результаты будут скрыты.');
        action(pane,anya?'Разрешить календарь':'Разрешить шкалы',()=>grant(true));
        return;
    }
    actions();
    if(anya)return calendar();
    return scales();
}
function ask(title,description,label,yes){
    showModal(title);
    node('p',description,'muted',body);
    const buttons=node('div','','buttons',body);
    action(buttons,label,yes);action(buttons,'Отмена',closeModal,'plain');
}
function explain(data){
    ask('Как читать '+data.week.label+'?',
        'В DeepSeek уйдёт только вымышленная запись срока. Сервер сверит полученные числа перед показом пояснения.',
        'Получить пояснение',async()=>{
            const version=modalVersion;
            const answer=await request('explain',{generation:data.generation,confirm:true});
            if(version!==modalVersion||!answer.verified||answer.clinical!==false)return;
            showModal('Срок '+data.week.label);
            node('p',answer.text,'',body);
            node('p','DeepSeek · Числа сверены с календарём. Клиническая проверка не проводилась.','muted small',body);
            action(body,'Понятно',closeModal);
        });
}
async function calendar(){
    const data=await request('ml/reasoning');
    if(data.calendar==='preview' && data.clinical===false && data.week && data.dating?.method==='lmp' && data.dating.conflicts?.length===0){
        const key=[data.generation,data.revision,data.asOf,data.gaDays].join('.');
        if(rendered!==key){
            view.replaceChildren();actions();
            window.G1Timeline.show(view,data,session.operator?()=>explain(data):null);
            rendered=key;
            action(permission,'Отметить исход',()=>ask('Завершить учебную беременность?',
                'Срок и план Ани будут скрыты. Для нового эпизода понадобится другой сценарий.',
                'Подтвердить исход',async()=>{
                    clear();
                    await request('ml/reasoning',{action:'report_outcome',generation:data.generation,confirm:true});
                    await load();
                }),'plain');
        }
        delayed(calendar);
        return;
    }
    if(rendered)closeModal();
    rendered=null;actions();
    if(data.activation){
        const pane=promptCard(format(data.activation.lmp),'В профиле Ани это первый день последней менструации. Подтвердите дату и текущую беременность, чтобы рассчитать срок.');
        action(pane,'Подтвердить дату и беременность',async()=>{
            await request('ml/reasoning',{action:'activate',token:data.activation.token,confirm:true});await load();
        });
        delayed(calendar);
    }else if(data.calendar==='pending'){
        promptCard('Считаем срок…','Обновляем календарь Ани. Данные появятся автоматически.');
        delayed(calendar,1800);
    }else if(data.calendar==='suppressed'){
        promptCard('Календарь скрыт',session.operator?'После отметки об исходе срок больше не отображается. Для нового примера выберите другой сценарий.':'Этот учебный эпизод завершён. Для нового примера нужен доступ к другой паре профилей.');
    }else{
        const pane=promptCard('Срок пока недоступен','Проверьте календарь через несколько секунд.');
        action(pane,'Проверить ещё раз',load);
    }
}
const scale=body=>request('emo/scales',body);
async function verifyKatya(){
    const {consents}=await request('ml/consent');
    if(!consents[0]?.granted || consents[0].revision!==consent.revision)return load();
    if(activeScale && !activeScale.busy){
        const reference=activeScale;
        const current=await scale({action:'read',id:reference.id});
        if(activeScale===reference && !reference.busy && reference.revision!==current.revision)renderAttempt(current);
    }
    delayed(verifyKatya);
}
function question(a){
    const {items,auxiliary_items:extra}=a.questionnaire.definition;
    const missing=items.find(i=>!(i.id in a.answers));
    const item=missing||extra.find(i=>!(i.id in a.auxiliaryAnswers));
    const label=missing?'Вопрос '+item.id+' из '+items.length:item?'Дополнительный вопрос':'Все ответы сохранены';
    return {item,missing,label};
}
async function scales(){
    activeScale=null;
    const catalogs=await Promise.all(['PHQ9','GAD7'].map(async code=>{
        const catalog=await scale({action:'list',code});
        const draft=catalog.attempts.find(a=>a.status==='in_progress');
        if(draft)catalog.draft=await scale({action:'read',id:draft.id});
        return catalog;
    }));
    view.replaceChildren();
    node('p','Катя планирует беременность. Выбирайте ответы за вымышленную героиню. Каждый ответ сохраняется сразу.','catalogIntro muted');
    const grid=node('div','','catalog');
    for(const catalog of catalogs){
        const f=catalog.forms[0];if(!f)continue;
        const pane=node('article','','panel scaleCard',grid),draft=catalog.draft;
        const head=node('div','','scaleTop',pane);
        graphic(head,f.code==='PHQ9'?'i-heart':'i-magic','ic scaleIcon');
        node('span',f.definition.items.length+' вопросов','eyebrow',head);
        node('h2',f.definition.title,'',pane);
        node('p',f.definition.instructions,'muted',pane);
        if(draft?.safetyGuidance)node('p',draft.safetyGuidance,'alert',pane).setAttribute('role','alert');
        if(draft)node('p',question(draft).label,'resume',pane);
        const box=node('div','','scaleActions',pane);
        const start=action(box,draft?'Продолжить черновик':'Начать опрос',async()=>{
            const a=await scale(draft?{action:'read',id:draft.id}:{action:'start',code:f.code,questionnaireId:f.id,clientRequestId:catalog.nextRequestId});
            renderAttempt(a,true);
        });
        start.setAttribute('aria-label',(draft?'Продолжить черновик':'Начать опрос')+' '+f.code);
        graphic(start,'i-next');
        for(const row of catalog.attempts.filter(a=>a.status==='completed').slice(0,3)){
            action(box,'Результат · '+format(row.completedAt),async()=>renderAttempt(await scale({action:'read',id:row.id}),true),'plain');
        }
    }
    if(!grid.children.length)node('p','Для этого профиля пока нет доступных шкал.');
    delayed(verifyKatya);
}
function renderAttempt(a,focus=false){
    activeScale={id:a.id,revision:a.revision,busy:false};
    view.replaceChildren();
    const pane=node('article','','panel attempt'),q=a.questionnaire,definition=q.definition;
    const title=node('div',q.code+' · '+(a.status==='completed'?format(a.completedAt):question(a).label),'eyebrow',pane);
    title.tabIndex=-1;
    if(a.safetyGuidance){
        const alert=node('p',a.safetyGuidance,'alert',pane);alert.setAttribute('role','alert');
    }
    if(a.status==='completed'){
        node('h2',a.result.total_score+' из '+a.result.maximum_score+' баллов','',pane);
        if(a.result.next_step!==a.safetyGuidance)node('p',a.result.next_step,'',pane);
        node('p','Учебный результат без клинической проверки. Шкала не устанавливает диагноз.','muted small',pane);
    }else{
        const {item,missing}=question(a);
        const progress=node('progress','','',pane);
        progress.max=definition.items.length+definition.auxiliary_items.length;
        progress.value=Object.keys(a.answers).length+Object.keys(a.auxiliaryAnswers).length;
        progress.setAttribute('aria-label','Сохранено ответов');
        if(item){
            node('p',definition.instructions,'muted small',pane);
            node('h2',item.text,'',pane);
            item.options.forEach((text,n)=>action(pane,text,async()=>{
                const ref=activeScale;
                ref.busy=true;
                pane.querySelectorAll('button').forEach(button=>button.disabled=true);
                try {
                    const field=missing?'answers':'auxiliary_answers';
                    const saved=await scale({action:'save',id:a.id,revision:a.revision,[field]:{[item.id]:n}});
                    if(activeScale===ref)renderAttempt(saved,true);
                } finally {
                    ref.busy=false;
                    pane.querySelectorAll('button').forEach(button=>button.disabled=false);
                }
            },'choice'));
        }else{
            node('h2','Можно подвести итог','',pane);
            action(pane,'Завершить и показать балл',async()=>renderAttempt(await scale({
                action:'complete',id:a.id,revision:a.revision,answers:a.answers,auxiliary_answers:a.auxiliaryAnswers
            }),true));
        }
    }
    action(pane,'К списку шкал',load,'plain');
    node('p',definition.attribution,'small muted attribution',pane);
    if(focus){
        title.focus({preventScroll:true});
        if(pane.getBoundingClientRect().top<0)pane.scrollIntoView();
    }
    delayed(verifyKatya);
}
function secretDisplay(value,label,hint){
    showModal(label);
    node('p',hint,'muted',body);
    const field=node('input','','',body);
    field.autocomplete='off';field.readOnly=true;field.value=value;field.id='code';
    field.setAttribute('aria-label',label);
    const copy=action(body,'Скопировать',async()=>{
        try{await navigator.clipboard.writeText(field.value);copy.textContent='Скопировано';}
        catch{field.select();copy.textContent='Скопируйте выделенный текст';}
    });
    action(body,'Закрыть',closeModal,'plain');
}
async function accessPanel(){
    const version=showModal('Управление доступом');
    const account=await request('colleague');
    if(version!==modalVersion)return;
    node('h3','Лео · '+(account.active?'доступ открыт':'доступ закрыт'),'',body);
    node('p','Все 32 сценария, шкалы и пояснение срока. Управлять доступом может только владелец.','muted small',body);
    action(body,account.active?'Сменить пароль':'Выдать доступ Лео',()=>ask(
        account.active?'Заменить пароль Лео?':'Открыть доступ Лео?',
        'Пароль будет показан один раз. Передайте его через защищённый канал. Предыдущие сессии Лео завершатся.',
        'Создать пароль',async()=>{
            const key=modalVersion;
            const r=await request('colleague',{action:'issue'});
            if(key===modalVersion)secretDisplay(r.password,'Пароль для Лео','Логин leo. Пароль действует до смены или отзыва. После закрытия окна посмотреть его снова нельзя.');
        }));
    if(account.active)action(body,'Отозвать доступ',()=>ask('Закрыть доступ Лео?','Пароль перестанет действовать. Текущие сессии Лео завершатся.',
        'Отозвать',async()=>{
            const key=modalVersion;
            await request('colleague',{action:'revoke'});
            if(key===modalVersion)await accessPanel();
        }),'plain');
    node('hr','','',body);
    node('h3','Гость · сценарий '+session.scenario,'',body);
    node('p','Только эта пара Аня и Катя. Код действует 10 минут, вход однократный.','muted small',body);
    action(body,'Создать код доступа',async()=>{
        const key=modalVersion;
        const ticket=await request('invite',{});
        if(key===modalVersion)secretDisplay(ticket.code,'Одноразовый код','Сценарий '+ticket.scenario+'. Для входа выберите «Код доступа». Код годен 10 минут.');
    },'secondary');
}
for(let n=1;n<=32;n++)byId('scenario').add(new Option(String(n),String(n)));
byId('scenario').onchange=e=>run(()=>change(session.profile,Number(e.target.value)));
for(const id of ['anya','katya'])byId(id).onclick=()=>run(()=>change(id,session.scenario));
function loginMode(once){
    singleUse=once;
    byId('account').setAttribute('aria-pressed',String(!once));
    byId('once').setAttribute('aria-pressed',String(once));
    byId('loginPair').hidden=!once;byId('loginLabel').hidden=once;
    form.elements.login.disabled=once;form.elements.pair.disabled=!once;
    form.elements.password.value='';
    form.elements.password.autocomplete=once?'one-time-code':'current-password';
    byId('secretLabel').textContent=once?'Одноразовый код':'Пароль';
}
byId('once').onclick=()=>loginMode(true);
byId('account').onclick=()=>loginMode(false);
loginMode(false);
form.onsubmit=e=>{
    e.preventDefault();
    const credentials=Object.fromEntries(new FormData(form));form.elements.password.value='';
    run(async()=>setup(await request('session',{login:singleUse?'g1':credentials.login,
        password:credentials.password,profile:'anya',scenario:singleUse?Number(credentials.pair):1})),form.querySelector('button.main'));
};
byId('exit').onclick=()=>run(async()=>{clear();try{await request('logout',{});}finally{reset();}});
byId('theme').onclick=()=>{
    const root=document.documentElement;
    const dark=root.dataset.theme==='dark'||(root.dataset.theme==='auto'&&matchMedia('(prefers-color-scheme: dark)').matches);
    root.dataset.theme=dark?'light':'dark';
};
byId('access').onclick=()=>run(accessPanel,byId('access'));
byId('close').onclick=closeModal;
modal.addEventListener('cancel',e=>{e.preventDefault();closeModal();});
window.addEventListener('pageshow',event=>{if(event.persisted)location.reload();});
document.addEventListener('visibilitychange',()=>{
    if(document.hidden||!session||!consent?.granted||modal.open)return;
    clearTimeout(timer);
    delayed(session.profile==='anya'?calendar:verifyKatya,0);
});
run(()=>setup(session));
