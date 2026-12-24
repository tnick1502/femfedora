/** G1_TEST_APP=/path/to/femfedora-app-ml node --test deployment/g1/test_colleague.cjs
 * Exercise the real gateway's handler and scrypt in memory. No sockets or environment credentials.
 */
const assert = require('node:assert/strict');
const {randomUUID, randomBytes, scryptSync} = require('node:crypto');
const {readFileSync} = require('node:fs');
const {createRequire} = require('node:module');
const {resolve} = require('node:path');
const {test} = require('node:test');
const {runInNewContext} = require('node:vm');

const app = createRequire(resolve(process.env.G1_TEST_APP || '../femfedora-app-ml', 'package.json'));
const {code} = app('esbuild').transformSync(readFileSync(resolve(__dirname,'gateway.ts'), 'utf8'),
    {loader:'ts', format:'cjs', target:'node22'});
const ownerPassword = randomBytes(32).toString('base64url');
const salt = randomBytes(16).toString('hex');
const env = {
    ML_SYNTHETIC_USERS:Array.from({length:64},()=>randomUUID()).join(','),
    EMO_SCREENING_DOCUMENT_ID:randomUUID(), ML_LOCAL_STAGE:'true',
    REASONING_URL:'http://reasoning:8000', EMO_BASE_URL:'http://emo:8000',
    EMO_CHAT_ENABLED:'0', EMO_SCALES_ENABLED:'1', REASONING_ENABLED:'true',
    ML_RING_MANUAL_ENABLED:'false', ML_RING_DISPLAY_ENABLED:'false', ML_RING_ANALYZE_ENABLED:'false',
    G1_SALT:salt, G1_HASH:scryptSync('owner\0'+ownerPassword,salt,32).toString('hex'),
};
const credentials = {login:'owner', password:ownerPassword, scenario:3, profile:'anya'};
const route = '/api/colleague';

async function boot(db) {
    const ready = Promise.withResolvers();
    const dependencies = {
        'node:http':{createServer:handler=>({listen:()=>ready.resolve(handler)})},
        'node:fs':{readFileSync:()=>Buffer.from('fixture')},
        'node:crypto':require('node:crypto'), 'node:util':require('node:util'), zod:app('zod'),
        '@/server/modules/ml/db':{
            mlConnectionString:()=> 'postgresql://integration@pg/integration',
            withMlTransaction:async work=>work({query:async(sql,params)=>{
                if(sql.includes('from public.g1_fixtures')){
                    return {rows:env.ML_SYNTHETIC_USERS.split(',').map((owner_id,slot)=>({slot,owner_id}))};
                }
                if(sql.startsWith('insert into public.g1_colleague')){
                    assert.equal(params.length,2);
                    assert.equal(params[0].length,32);
                    assert.equal(params[1].length,32);
                    db.row={salt:params[0],password_hash:params[1],revision:randomUUID()};
                }
                if(sql.startsWith('delete from public.g1_colleague')) delete db.row;
                return {rows:db.row?[db.row]:[]};
            }}),
        },
        '@/server/modules/ml/consent':{
            assertConsentSession(){}, ConsentConflict:class extends Error{}, ConsentDenied:class extends Error{},
            listConsents:async()=>[], requireMlConsent:async()=> 'revision',
        },
        '@/server/modules/reasoning/episode':{
            SourceConflict:class extends Error{}, generation:()=> 'a'.repeat(64),
            activeEpisode:async()=>({pid:'test',projection:{factsSeq:1}}),
            preview:async()=>({calendar:'preview', generation:'a'.repeat(64), revision:'r', gaDays:108, asOf:'day'}),
        },
        '@/server/modules/reasoning/core':{requestCore:async()=>({
            meta:{pregnancy_id:'test',as_of_date:'day',facts_seq:1},antenatal_closed:false,
            week:{label:'15+3',ga_days:108},dating:{method:'lmp',confidence:'low',conflicts:[]},timeline:[],
        })},
        '@/server/modules/emo/scales':{}, '@/server/modules/emo/policy':{EmoError:class extends Error{}},
    };
    runInNewContext(code, {
        process:{env}, require:name=>dependencies[name], URL, Buffer, Headers, AbortSignal,
        setInterval:()=>({unref(){}}), fetch:async()=>({ok:true,json:async()=>({verified:true})}),
        console:{warn(){}, error(){ready.reject(new Error('Fixture initialization failed'));}},
    });
    const handle=await ready.promise;
    return async (session,url,body,status=200)=>{
        const headers={'content-type':'application/json','x-real-ip':'test'};
        if(session) headers.authorization='Bearer '+session.accessToken;
        const request={url,headers,method:body===undefined?'GET':'POST',
            async *[Symbol.asyncIterator](){yield Buffer.from(JSON.stringify(body));}};
        const response={headers:{},setHeader(k,v){this.headers[k]=v;},
            writeHead(n){this.status=n;return this;}, end(data){this.body=JSON.parse(data);}};
        await handle(request,response);
        assert.equal(response.status,status,url);
        assert.match(response.headers['Cache-Control'],/no-store/);
        if(status>=400) assert.deepEqual(Object.keys(response.body),['error']);
        return response.body;
    };
}

test('Persistent colleague login, all scenarios, revocation and guest isolation',async()=>{
    const db={};
    const request=await boot(db);
    const owner=await request(null,'/api/session',credentials);
    assert.ok(owner.owner && owner.operator);
    await request(null,route,{action:'issue'},401);
    assert.deepEqual(await request(owner,route),{login:'leo',active:false});
    const ticket=await request(owner,'/api/invite',{});
    const guest=await request(null,'/api/session',{...credentials,login:'g1',password:ticket.code});
    assert.ok(!guest.operator && !guest.owner);
    await request(guest,'/api/switch',{profile:'anya',scenario:4},403);
    await request(owner,route,{action:'issue',password:'manual'},422);
    const first=await request(owner,route,{action:'issue'});
    assert.ok(first.active && first.login==='leo' && /^[\w-]{43}$/.test(first.password));
    assert.deepEqual(await request(owner,route),{login:'leo',active:true});
    const peer=await boot(db); // A process restart retains only the hash and revision.
    const login=(client,password,status=200)=>client(null,'/api/session',{...credentials,login:'leo',password},status);
    const old=await login(peer,first.password);
    const leo=await login(request,first.password);
    assert.ok(leo.operator && !leo.owner && !('revision' in leo) && !('password' in leo));
    for(const user of [guest,leo]){
        await request(user,route,undefined,404);
        await request(user,route,{action:'issue'},404);
        await request(user,route,{action:'revoke'},404);
        await request(user,'/api/invite',{},404);
    }
    const next=await request(leo,'/api/switch',{profile:'anya',scenario:32});
    assert.ok(next.operator && !next.owner && next.expires===leo.expires && next.scenario===32);
    await request(leo,'/api/ml/consent',undefined,401);
    const explain={generation:'a'.repeat(64),confirm:true};
    assert.ok((await request(next,'/api/explain',explain)).verified);
    await request(guest,'/api/explain',explain,404);
    const second=await request(owner,route,{action:'issue'});
    assert.ok(second.password!==first.password);
    await request(next,'/api/ml/consent',undefined,401);
    await peer(old,'/api/ml/consent',undefined,401);
    await login(peer,first.password,401);
    const current=await login(request,second.password);
    assert.deepEqual(await request(owner,route,{action:'revoke'}),{login:'leo',active:false});
    await request(current,'/api/switch',{profile:'katya',scenario:1},401);
    await login(peer,second.password,401);
    assert.ok(!db.row);
    await request(guest,'/api/ml/consent');
    assert.deepEqual(await request(owner,route),{login:'leo',active:false});
});

test('Concurrent management requests do not issue two passwords',async()=>{
    const request=await boot({});
    const owner=await request(null,'/api/session',credentials);
    const issue=request(owner,route,{action:'issue'});
    await request(owner,route,{action:'issue'},409);
    assert.ok((await issue).active);
});
