'use strict';
const byId=id=>document.getElementById(id);
const view=byId('stage'), permission=byId('permission'), form=byId('signin'), error=byId('error');
let session=JSON.parse(sessionStorage.getItem('g1')||'null');
let epoch=0, timer, expiry, consent, activeScale, explanation;
const format=day=>new Date(day).toLocaleDateString('ru-RU',{day:'numeric',month:'long',year:'numeric',timeZone:'Europe/Moscow'});
const outdated=Symbol();
const node=(tag,text='',cls='',parent=view)=>{
    const el=document.createElement(tag);el.className=cls;el.textContent=text;parent.append(el);return el;
};
const card=()=>node('article','','card');
function action(parent,label,fn,cls='main'){
    const button=node('button',label,cls,parent);
    button.onclick=()=>run(fn,button);
    return button;
}
function clear(){
    epoch++;clearTimeout(timer);explanation=null;view.replaceChildren();permission.replaceChildren();
    byId('code').value='';byId('dialog').close();error.hidden=true;
}
function reset(){
    clear();clearTimeout(expiry);sessionStorage.removeItem('g1');session=null;consent=null;
    byId('welcome').hidden=false;byId('exit').hidden=byId('invite').hidden=byId('desk').hidden=true;
}
async function request(path,data,method=data?'POST':'GET'){
    const version=epoch;
    const headers={'Content-Type':'application/json'};
    if(session){
        headers.Authorization='Bearer '+session.accessToken;
        headers['X-ML-Expected-User']=session.userId;
    }
    const response=await fetch('api/'+path,{method,headers,cache:'no-store',credentials:'omit',
        redirect:'error',body:data?JSON.stringify(data):undefined,signal:AbortSignal.timeout(32000)});
    const result=await response.json();
    if(epoch!==version)throw outdated;
    if(!response.ok){
        if(response.status===401)reset();
        if(response.status===403 || response.status===409)clear();
        const problem=new Error('request');problem.status=response.status;throw problem;
    }
    return result;
}
async function run(fn,button){
    if(button)button.disabled=true;
    error.hidden=true;
    try{await fn();}
    catch(e){
        if(e===outdated)return;
        error.textContent=({401:'Проверьте данные для входа. Одноразовый код работает только один раз.',
          403:'Проверьте разрешение на использование демо.',409:'Состояние изменилось. Обновите данные.',
          429:'Слишком много попыток. Подождите минуту.',502:'Пояснение временно недоступно.'})[e.status]
          ||'Не удалось получить подтверждение от сервера. Проверьте сохранённые данные.';
        if(session) action(error,'Обновить',load,'quiet');
        error.hidden=false;
    }finally{if(button)button.disabled=false;}
}
function setup(s){
    clear();session=s;activeScale=null;
    if(!s || s.expires<=Date.now())return reset();
    sessionStorage.setItem('g1',JSON.stringify(s));clearTimeout(expiry);expiry=setTimeout(reset,s.expires-Date.now());
    byId('welcome').hidden=true;byId('exit').hidden=byId('desk').hidden=false;
    byId('invite').hidden=!s.operator;byId('scenario').value=s.scenario;byId('scenario').closest('label').hidden=!s.operator;
    for(const id of ['anya','katya'])byId(id).setAttribute('aria-pressed',String(s.profile===id));
    const anya=s.profile==='anya';
    byId('module').textContent=anya?'Reasoning · Предпросмотр':'EMO · Mock';
    byId('title').textContent=anya?'Календарь беременности':'Шкалы самочувствия';
    byId('subtitle').textContent=anya?'Аня подтверждает дату из учебного профиля. Календарь покажет полные недели и дни.':'Катя планирует беременность. Выбирайте ответы за вымышленную героиню. Каждый ответ сохраняется сразу.';
    return load();
}
async function change(profile,scenario){
    clear();consent=null;
    const controls=['anya','katya','scenario','exit'].map(byId);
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
async function load(){
    clear();
    const anya=session.profile==='anya';
    [consent]=(await request('ml/consent')).consents;
    if(!consent.granted){
        const pane=card();
        node('h2','Разрешение для демо','',pane);
        node('p',anya?'Разрешите использовать дату Ани для расчёта срока. После отзыва срок будет скрыт.':'Разрешите сохранять ответы Кати и рассчитывать баллы. После отзыва доступ к результатам закроется.','',pane);
        action(pane,anya?'Разрешить календарь':'Разрешить шкалы',()=>grant(true));
        return;
    }
    action(permission,'Отозвать разрешение',()=>grant(false),'quiet');
    if(anya)return calendar();
    return scales();
}
async function calendar(){
    const data=await request('ml/reasoning');
    view.replaceChildren();
    const pane=card();
    if(data.activation){
        node('div','Первый день последней менструации','kicker',pane);
        node('h2',format(data.activation.lmp),'date',pane);
        node('p','Эта дата относится к текущей беременности Ани.','',pane);
        action(pane,'Подтвердить дату и беременность',async()=>{
            await request('ml/reasoning',{action:'activate',token:data.activation.token,confirm:true});await load();
        });
    }else if(data.calendar==='pending'){
        node('h2','Считаем срок…','',pane);timer=setTimeout(()=>run(calendar),1800);
    }else if(data.calendar==='preview' && data.clinical===false && data.week){
        node('div','На '+format(data.asOf),'kicker',pane);
        node('div',data.week.label,'term',pane);
        const track=node('div','','track',pane);
        const day=data.gaDays%7;
        for(let i=0;i<7;i++)node('span','',i<day?'past':i===day?'today':'',track);
        node('h3',Math.floor(data.gaDays/7)+' полн. нед. и '+day+' дн.','',pane);
        node('small','Расчёт по дате менструации. Предварительный срок без клинической проверки.','',pane);
        if(!data.timeline.length)node('p','Окна обследований скрыты до подтверждения профиля беременности.','note',pane);
        if(explanation?.revision===data.revision)node('p',explanation.text,'explanation',pane);
        if(session.operator)action(pane,'Пояснить запись с DeepSeek',async()=>{
            if(!confirm('Передать DeepSeek только вымышленный срок для пояснения записи?'))return;
            const answer=await request('explain',{generation:data.generation,confirm:true});
            if(answer.verified && answer.clinical===false){
                explanation={revision:data.revision,text:answer.text};
                const target=view.querySelector('.card');
                if(target?.querySelector('.term')){target.querySelector('.explanation')?.remove();node('p',answer.text,'explanation',target);}
            }
        },'');
        action(pane,'Отметить исход',async()=>{
            if(!confirm('Завершить этот учебный эпизод? Для нового выберите другой сценарий.'))return;
            clear();
            await request('ml/reasoning',{action:'report_outcome',generation:data.generation,confirm:true});await load();
        },'quiet');
        timer=setTimeout(()=>run(async()=>{try{await calendar();}catch(e){if(e!==outdated)view.replaceChildren();throw e;}}),30000);
    }else if(data.calendar==='suppressed'){
        node('h2','Календарь скрыт','',pane);
        node('p','После отметки об исходе срок больше не отображается. Для нового примера выберите другой сценарий.','',pane);
    }else{
        node('h2','Срок пока недоступен','',pane);action(pane,'Проверить ещё раз',load);
    }
}
const scale=body=>request('emo/scales',body);
async function scales(){
    activeScale=null;
    const catalogs=await Promise.all(['PHQ9','GAD7'].map(code=>scale({action:'list',code})));
    view.replaceChildren();
    for(const catalog of catalogs){
        const f=catalog.forms[0];if(!f)continue;
        const pane=card(),draft=catalog.attempts.find(a=>a.status==='in_progress');
        node('div',f.code+' · '+f.definition.items.length+' вопросов','kicker',pane);
        node('h2',f.definition.title,'date',pane);
        node('p',f.definition.instructions,'',pane);
        action(pane,draft?'Продолжить черновик':'Начать опрос',async()=>{
            const a=await scale(draft?{action:'read',id:draft.id}:{action:'start',code:f.code,questionnaireId:f.id,clientRequestId:catalog.nextRequestId});
            renderAttempt(a);
        });
        for(const row of catalog.attempts.filter(a=>a.status==='completed').slice(0,3)){
            action(pane,'Результат · '+format(row.completedAt),async()=>renderAttempt(await scale({action:'read',id:row.id})),'quiet');
        }
    }
    if(!view.children.length)node('p','Для этого профиля пока нет доступных шкал.');
}
function renderAttempt(a){
    activeScale=a.id;view.replaceChildren();
    const pane=card(),q=a.questionnaire,definition=q.definition;
    if(a.safetyGuidance){
        const alert=node('p',a.safetyGuidance,'alert',pane);alert.setAttribute('role','alert');
    }
    if(a.status==='completed'){
        node('div',q.code+' · '+format(a.completedAt),'kicker',pane);
        node('h2',a.result.total_score+' из '+a.result.maximum_score+' баллов','date',pane);
        if(a.result.next_step!==a.safetyGuidance)node('p',a.result.next_step,'',pane);
        node('small','Учебный результат без клинической проверки. Шкала не устанавливает диагноз.','',pane);
    }else{
        const items=definition.items,missing=items.find(i=>!(i.id in a.answers));
        const extra=definition.auxiliary_items.find(i=>!(i.id in a.auxiliaryAnswers));
        const item=missing||extra;
        if(item){
            const position=missing?'Вопрос '+item.id+' из '+items.length:'Дополнительный вопрос';
            node('div',q.code+' · '+position,'kicker',pane);
            node('h3',item.text,'date',pane);
            item.options.forEach((text,n)=>action(pane,text,async()=>{
                pane.querySelectorAll('button').forEach(button=>button.disabled=true);
                const field=missing?'answers':'auxiliary_answers';
                const saved=await scale({action:'save',id:a.id,revision:a.revision,[field]:{[item.id]:n}});
                if(activeScale===a.id)renderAttempt(saved);
            },'choice'));
        }else{
            node('h2','Все ответы сохранены','',pane);
            action(pane,'Завершить и показать балл',async()=>renderAttempt(await scale({
                action:'complete',id:a.id,revision:a.revision,answers:a.answers,auxiliary_answers:a.auxiliaryAnswers
            })));
        }
        node('small','Черновик сохраняется после каждого ответа.','',pane);
    }
    action(pane,'К списку шкал',load,'quiet');
    node('small',definition.attribution,'',pane);
}
for(let n=1;n<=32;n++)byId('scenario').add(new Option(String(n),String(n)));
byId('scenario').onchange=e=>run(()=>change(session.profile,Number(e.target.value)));
for(const id of ['anya','katya'])byId(id).onclick=()=>run(()=>change(id,session.scenario));
form.elements.login.oninput=()=>{byId('loginPair').hidden=form.elements.login.value!=='g1';};
form.onsubmit=e=>{
    e.preventDefault();
    const credentials=Object.fromEntries(new FormData(form));form.elements.password.value='';
    run(async()=>setup(await request('session',{login:credentials.login,password:credentials.password,profile:'anya',scenario:credentials.login==='g1'?Number(credentials.pair):1})),form.querySelector('button'));
};
byId('exit').onclick=()=>run(async()=>{clear();try{await request('logout',{});}finally{reset();}});
byId('theme').onclick=()=>{
    const root=document.documentElement;
    const dark=root.dataset.theme==='dark'||(root.dataset.theme==='auto'&&matchMedia('(prefers-color-scheme: dark)').matches);
    root.dataset.theme=dark?'light':'dark';
};
byId('invite').onclick=()=>run(async()=>{
    const ticket=await request('invite',{});
    byId('code').value=ticket.code;byId('pairInfo').textContent='Сценарий '+ticket.scenario+'.';
    byId('copy').textContent='Скопировать';byId('dialog').showModal();
});
byId('copy').onclick=()=>run(async()=>{
    await navigator.clipboard.writeText(byId('code').value);byId('copy').textContent='Скопировано';
});
byId('close').onclick=()=>byId('dialog').close();
byId('dialog').onclose=()=>{byId('code').value='';};
window.addEventListener('pageshow',event=>{if(event.persisted)location.reload();});
document.addEventListener('visibilitychange',()=>{
    if(document.hidden || !session) return;
    if(session.profile==='katya' && activeScale){
        const id=activeScale;clear();
        run(async()=>{
            const a=await scale({action:'read',id});
            action(permission,'Отозвать разрешение',()=>grant(false),'quiet');
            renderAttempt(a);
        });
    }else run(load);
});
run(()=>setup(session));
