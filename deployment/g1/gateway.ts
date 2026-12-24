/** G1 only. Built against the application's own modules. No generic HTTP proxy. */
import {createServer} from 'node:http';
import {readFileSync} from 'node:fs';
import {randomBytes, scrypt, timingSafeEqual} from 'node:crypto';
import {promisify} from 'node:util';
import {z} from 'zod';
import {mlConnectionString, withMlTransaction as tx} from '@/server/modules/ml/db';
import {assertConsentSession, changeConsent, listConsents, requireMlConsent, ConsentDenied, ConsentConflict} from '@/server/modules/ml/consent';
import {activate, activeEpisode, generation, preview, reportOutcome, SourceConflict} from '@/server/modules/reasoning/episode';
import {requestCore} from '@/server/modules/reasoning/core';
import {handleScale} from '@/server/modules/emo/scales';
import {EmoError} from '@/server/modules/emo/policy';

const env = process.env;
const db = new URL(mlConnectionString());
const owners = z.array(z.uuid()).length(64).parse(env.ML_SYNTHETIC_USERS?.split(','));
const doc = z.uuid().parse(env.EMO_SCREENING_DOCUMENT_ID);
if (env.ML_LOCAL_STAGE !== 'true' || db.hostname !== 'pg' || db.pathname !== '/integration'
    || db.username !== 'integration' || env.SUPABASE_SERVICE_ROLE_KEY || new Set(owners).size !== owners.length
    || env.REASONING_URL !== 'http://reasoning:8000' || env.EMO_BASE_URL !== 'http://emo:8000'
    || env.EMO_CHAT_ENABLED !== '0' || env.EMO_SCALES_ENABLED !== '1' || env.REASONING_ENABLED !== 'true'
    || ['MANUAL','DISPLAY','ANALYZE'].some(k=>env['ML_RING_'+k+'_ENABLED']!=='false')
    || !env.G1_SALT || !env.G1_HASH || env.LLM_API_KEY) throw Error('G1 configuration rejected');

async function fixtures() {
    await tx(async client=>{
        await client.query('select pg_advisory_xact_lock(61782)');
        await client.query('select login, salt, password_hash, revision, issued_at from public.g1_colleague where false');
        const existing = (await client.query('select slot,owner_id from public.g1_fixtures')).rows;
        if (existing.some(row=>owners[row.slot]!==row.owner_id)) throw Error('G1 identity rotation rejected');
        // One independent pair per scenario. An outcome never resurrects the same pregnancy.
        for (const [slot,id] of owners.entries()) {
            if (existing.some(row=>row.slot===slot)) continue;
            const anya = slot%2===0;
            await client.query('insert into public.g1_fixtures(slot,owner_id) values ($1,$2)',[slot,id]);
            await client.query("insert into public.tg_users(id,timezone) values ($1,'Europe/Moscow')",[id]);
            await client.query("insert into public.user_profiles(tg_user_id,version,profile_data) values ($1,1,$2)",[id,{
                reproductive_health:anya ? {current_state:'pregnant',active_pregnancy:{
                    last_menstrual_period:new Date(Date.now()-108*86400000).toISOString().slice(0,10)
                }} : {current_state:'planning'}
            }]);
            // Fixed test receipt for a synthetic document, independent of revocable ML permission.
            if (!anya) await client.query("insert into public.user_legal_consents(id,document_id,document_version,tg_user_id,accepted_at) values(gen_random_uuid(),$1,'g1',$2,now())",[doc,id]);
        }
        await client.query("insert into public.legal_documents(id,version,is_active) select $1,'g1',true where not exists(select 1 from public.legal_documents where id=$1)",[doc]);
    });
}

const sessionInput = z.strictObject({profile:z.enum(['anya','katya']),scenario:z.int().min(1).max(32).default(1)});
const login = sessionInput.extend({login:z.string().min(1).max(128).refine(s=>!s.includes('\0')),password:z.string().min(1).max(512)});
const manageColleague = z.strictObject({action:z.enum(['issue','revoke'])});
const consent = z.strictObject({scope:z.enum(['reasoning','emo']),granted:z.boolean(),expectedRevision:z.uuid().nullable()});
const token = z.string().regex(/^[0-9a-f]{64}$/);
const command = z.discriminatedUnion('action',[
    z.strictObject({action:z.literal('activate'),token,confirm:z.literal(true)}),
    z.strictObject({action:z.literal('report_outcome'),generation:token,confirm:z.literal(true)})
]);
const details = z.object({
    meta:z.object({pregnancy_id:z.string(),as_of_date:z.string(),facts_seq:z.int()}),
    antenatal_closed:z.literal(false),
    week:z.object({label:z.string(),ga_days:z.int()}),
    dating:z.object({method:z.string(),confidence:z.enum(['low','high']),conflicts:z.array(z.object({method:z.string(),diff_days:z.int()}))}),
    timeline:z.array(z.object({id:z.string(),status:z.string()}))
});
async function calendar(user:string) {
    return tx(async client=>{
        const revision=await requireMlConsent(user,'reasoning',undefined,client);
        const value=await preview(client,user,revision);
        await requireMlConsent(user,'reasoning',revision,client);
        if (value.calendar!=='preview' || !('gaDays' in value) || value.gaDays==null) return value;
        const episode=await activeEpisode(client,user,revision);
        if (!episode?.pid || generation(episode)!==value.generation) throw new SourceConflict();
        const raw=details.parse(await requestCore('APP','GET','/v1/pregnancies/'+episode.pid+'/state'));
        if (raw.meta.pregnancy_id!==episode.pid || raw.meta.as_of_date!==value.asOf ||
            raw.meta.facts_seq!==(episode.projection as any).factsSeq || raw.week.ga_days!==value.gaDays ||
            raw.week.label!==Math.floor(value.gaDays/7)+'+'+value.gaDays%7) throw new SourceConflict();
        const current=await preview(client,user,revision);
        await requireMlConsent(user,'reasoning',revision,client);
        if (!('revision' in current) || current.revision!==value.revision || current.calendar!=='preview') throw new SourceConflict();
        return {...value,week:{label:raw.week.label},dating:raw.dating,timeline:raw.timeline};
    });
}

type Access = {role:'owner'} | {role:'guest'} | {role:'colleague';revision:string};
type Session = z.infer<typeof sessionInput> & {userId:string;expires:number;access:Access};
const sessions=new Map<string,Session>();
const invites=new Map<string,{expires:number;scenario:number}>();
const rates=new Map<string,number>();
setInterval(()=>{
    rates.clear();
    for (const [k,s] of sessions) if(s.expires<=Date.now()) sessions.delete(k);
    for (const [k,t] of invites) if(t.expires<=Date.now()) invites.delete(k);
},60000).unref();
function limited(k:string,max:number){
    const n=(rates.get(k)??0)+1; rates.set(k,n); return n>max;
}
const secret=()=>randomBytes(32).toString('base64url');
const scryptAsync=promisify(scrypt);
const digestPassword=async(name:string,password:string,salt:string)=>
    await scryptAsync(name+'\0'+password,salt,32) as Buffer;

async function colleagueRevision():Promise<string|undefined> {
    return tx(async client=>(await client.query<{revision:string}>(
        "select revision from public.g1_colleague where login='leo'"
    )).rows[0]?.revision);
}

async function authenticate(name:string,password:string):Promise<Access|null> {
    const owner=await digestPassword(name,password,env.G1_SALT!);
    if(timingSafeEqual(owner,Buffer.from(env.G1_HASH!,'hex'))) return {role:'owner'};
    if(name!=='leo') return null;
    const row=await tx(async client=>(await client.query<{salt:string;password_hash:Buffer;revision:string}>(
        "select salt, password_hash, revision from public.g1_colleague where login='leo'"
    )).rows[0]);
    if(!row) return null;
    const candidate=await digestPassword(name,password,row.salt);
    // A slow password check must not recreate a session after a concurrent revoke.
    if(!timingSafeEqual(candidate,row.password_hash) || await colleagueRevision()!==row.revision) return null;
    return {role:'colleague',revision:row.revision};
}

let changingColleague=false;
async function updateColleague(action:'issue'|'revoke',valid:()=>boolean) {
    if(changingColleague) throw new ConsentConflict();
    changingColleague=true;
    try {
        const password=action==='issue'?secret():undefined;
        const salt=randomBytes(16).toString('hex');
        const hash=password && await digestPassword('leo',password,salt);
        await tx(async client=>{
            if(!valid()) throw new ConsentConflict();
            if(hash){
                await client.query(`insert into public.g1_colleague(login,salt,password_hash)
                    values ('leo',$1,$2) on conflict (login) do update set
                    salt=excluded.salt, password_hash=excluded.password_hash,
                    revision=excluded.revision, issued_at=excluded.issued_at`,[salt,hash]);
            }else{
                await client.query("delete from public.g1_colleague where login='leo'");
            }
            if(!valid()) throw new ConsentConflict();
        });
        for(const [key,item] of sessions) if(item.access.role==='colleague') sessions.delete(key);
        return {login:'leo',active:!!password,password};
    } finally { changingColleague=false; }
}

function start(input:z.infer<typeof sessionInput>,access:Access,expires=Date.now()+3600_000) {
    const {profile,scenario}=input;
    const userId=owners[(scenario-1)*2+Number(profile==='katya')];
    const accessToken=secret();
    const item={profile,scenario,userId,expires};
    sessions.set(accessToken,{...item,access});
    return {...item,accessToken,operator:access.role!=='guest',owner:access.role==='owner'};
}
const assets = new Map([
    ['/', ['index.html','text/html; charset=utf-8']],['/app.js',['app.js','text/javascript; charset=utf-8']],
    ['/plan.js',['plan.js','text/javascript; charset=utf-8']],['/timeline.js',['timeline.js','text/javascript; charset=utf-8']],
    ['/g1.css',['g1.css','text/css; charset=utf-8']],['/emo.css',['emo.css','text/css; charset=utf-8']],
    ...['geologica','literata'].flatMap(f=>['latin','cyrillic'].map(l=>{
        const name='fonts/'+f+'-'+l+'-wght-normal.woff2';
        return ['/'+name,[name,'font/woff2']];
    }))
] as [string,string[]][]);
// Fail before accepting traffic if any required asset is unreadable.
const content=new Map([...assets].map(([key,[file,mime]])=>[key,{mime,bytes:readFileSync('public/'+file)}]));
const app=createServer(async(req,res)=>{
    const path=req.url??'', method=req.method;
    const ip=String(req.headers['x-real-ip']??req.socket.remoteAddress);
    const auth=req.headers.authorization?.match(/^Bearer ([\w-]{43})$/)?.[1]??'';
    const current=sessions.get(auth);
    const valid=()=>!!current && current.expires>Date.now() && sessions.get(auth)===current;
    res.setHeader('Cache-Control','private, no-store');
    res.setHeader('X-Content-Type-Options','nosniff');
    res.setHeader('Referrer-Policy','no-referrer');
    res.setHeader('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'");
    const send=(status:number,data:unknown={error:'unavailable'})=>{
        if(res.headersSent || res.destroyed) return;
        if(status<300 && current && !valid() && path!=='/api/switch' && path!=='/api/logout') {
            status=401; data={error:'session_changed'};
        }
        res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'}).end(JSON.stringify(data));
    };
    try {
        if(method==='GET' && content.has(path)){
            const {mime,bytes}=content.get(path)!;
            res.writeHead(200,{'Content-Type':mime}).end(bytes); return;
        }
        if(path==='/health' && method==='GET') return send(200,{stage:'G1',clinical:false});
        if((req.headers.origin && req.headers.origin!==env.G1_ORIGIN) || req.headers['sec-fetch-site']==='cross-site') return send(403);
        if(limited(ip,240)) return send(429);
        let body:unknown;
        if(method!=='GET'){
            if(req.headers['content-type']?.split(';')[0]!=='application/json') return send(415);
            const chunks=[]; let size=0;
            for await(const part of req){ size+=part.length; if(size>4096) return send(413); chunks.push(part); }
            try {body=JSON.parse(Buffer.concat(chunks).toString('utf8'));} catch {return send(400);}
        }
        if(path==='/api/session' && method==='POST'){
            if(limited('login:'+ip,8)||limited('logins',50)) return send(429);
            const input=login.parse(body);
            const ticket=invites.get(input.password);
            if(input.login==='g1' && ticket && ticket.expires>Date.now() && ticket.scenario===input.scenario){
                invites.delete(input.password);
                return send(200,start(input,{role:'guest'}));
            }
            const access=await authenticate(input.login,input.password);
            if(!access) return send(401);
            return send(200,start(input,access));
        }
        if(!current || !valid()) return send(401,{error:'unauthorized'});
        const {userId,profile,access}=current;
        assertConsentSession(userId,new Headers({'X-ML-Expected-User':String(req.headers['x-ml-expected-user']??userId)}));
        if(path==='/api/logout' && method==='POST'){ sessions.delete(auth);return send(200,{ok:true}); }
        if(access.role==='colleague' && (await colleagueRevision()!==access.revision || !valid())){
            sessions.delete(auth);
            return send(401,{error:'session_changed'});
        }
        if(path==='/api/colleague' && access.role==='owner'){
            if(method==='GET') return send(200,{login:'leo',active:!!await colleagueRevision()});
            if(method==='POST'){
                const {action}=manageColleague.parse(body);
                if(action==='issue' && limited('issue',6)) return send(429);
                return send(200,await updateColleague(action,valid));
            }
        }
        if(path==='/api/invite' && access.role==='owner' && method==='POST'){
            if(limited('invite',6)) return send(429);
            const code=secret(); invites.set(code,{expires:Date.now()+600000,scenario:current.scenario}); return send(200,{code,scenario:current.scenario});
        }
        if(path==='/api/switch' && method==='POST'){
            const next=sessionInput.parse(body);
            if(access.role==='guest' && current.scenario!==next.scenario) return send(403);
            sessions.delete(auth);
            return send(200,start(next,access,current.expires));
        }
        const scope=profile==='anya'?'reasoning':'emo';
        if(path==='/api/ml/consent' && (method==='GET'||method==='PUT')){
            if(method==='PUT'){
                const data=consent.parse(body);
                if(data.scope!==scope) return send(403);
                await changeConsent(userId,scope,data.granted,data.expectedRevision);
            }
            return send(200,{consents:(await listConsents(userId)).filter(c=>c.scope===scope)});
        }
        if(path==='/api/emo/scales' && profile==='katya' && method==='POST')
            return send(200,await handleScale(userId,body));
        if(path==='/api/ml/reasoning' && profile==='anya'){
            if(method==='GET') return send(200,await calendar(userId));
            if(method==='POST'){
                const action=command.parse(body);
                await tx(async client=>{
                    const rev=await requireMlConsent(userId,'reasoning',undefined,client);
                    if(action.action==='activate') await activate(client,userId,rev,action.token);
                    else {
                        const ep=await activeEpisode(client,userId,rev,true);
                        if(!ep || generation(ep)!==action.generation) throw new SourceConflict();
                        await reportOutcome(client,ep.id);
                    }
                    await requireMlConsent(userId,'reasoning',rev,client);
                });
                return send(202,{contract:'app-reasoning/1',clinical:false,receipt:{status:'saved',assessment:'unavailable'},
                    calendar:{status:action.action==='activate'?'pending':'suppressed'}});
            }
        }
        if(path==='/api/explain' && access.role!=='guest' && profile==='anya' && method==='POST'){
            const {generation:id}=z.strictObject({generation:token,confirm:z.literal(true)}).parse(body);
            const before=await calendar(userId);
            if(!('week' in before)||before.generation!==id || !valid()) return send(409);
            if(limited('model',4)) return send(429);
            const r=await fetch('http://explain:8030/label',{method:'POST',redirect:'error',
                body:JSON.stringify({days:before.gaDays}),signal:AbortSignal.timeout(24000)});
            if(!r.ok) return send(502);
            const result=await r.json();
            const after=await calendar(userId);
            if(!('week' in after)||after.generation!==id||after.revision!==before.revision) return send(409);
            return send(200,result);
        }
        send(404,{error:'not_enabled'});
    } catch(e) {
        if(e instanceof ConsentDenied) return send(403,{error:'consent_required'});
        if(e instanceof ConsentConflict || e instanceof SourceConflict) return send(409,{error:'source_changed'});
        if(e instanceof EmoError) return send(e.status,{error:e.code});
        if(e instanceof z.ZodError) return send(422,{error:'invalid_input'});
        console.warn('G1 request failed',e instanceof Error ? e.name : 'unknown');
        send(503);
    }
});
fixtures().then(()=>app.listen(3002)).catch(()=>{console.error('G1 fixture check failed');process.exit(1)});
