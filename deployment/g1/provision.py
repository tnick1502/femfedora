"""Run on the synthetic host, from /opt/fem-ml-stage, with umask 077."""
import hashlib
import os
from pathlib import Path
import secrets
import uuid

os.umask(0o077)

def read(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            result[key] = value.strip().strip("\"'")
    return result

def write(path, values):
    tmp = Path(path + '.next')
    tmp.write_text(''.join(f"{key}={value}\n" for key,value in values.items()))
    tmp.chmod(0o600)
    tmp.replace(path)

emo = read('emo.env')
assert emo['APP_ENV']=='test' and emo['AI_MODE']=='mock' and emo['EXTERNAL_AI_ALLOWED']=='false'
assert emo['PILOT_RELEASE']=='2026-12-12.1'
stage = read('stage.env')
assert stage['ML_LOCAL_STAGE']=='true' and '@pg:5432/integration' in stage['ML_DATABASE_URL']
app = read('bff.env')
source = read('/opt/emo-core/source/emo_core/.env')
assert source['LLM_BASE_URL'].rstrip('/') in ('https://api.deepseek.com','https://api.deepseek.com/v1')
assert source['LLM_MODEL'].startswith('deepseek-') and source['LLM_API_KEY']
assert source['APP_LOGIN'] and source['APP_PASSWORD']
salt = secrets.token_hex(16)
identity = (source['APP_LOGIN'] + '\0' + source['APP_PASSWORD']).encode()
digest = hashlib.scrypt(identity,salt=salt.encode(),n=16384,r=8,p=1,dklen=32)
if not Path('g1-ids.env').exists():
    write('g1-ids.env',{'ML_SYNTHETIC_USERS':','.join(str(uuid.uuid4()) for _ in range(64))})
for name in ['ML_RING_MANUAL_ENABLED','ML_RING_ANALYZE_ENABLED','ML_RING_DISPLAY_ENABLED']:
    stage[name]='false'
write('stage.env',stage)
write('g1-model.env',{k:source[k] for k in ['LLM_API_KEY','LLM_MODEL','LLM_BASE_URL']})
# No delete, events or administrative keys at the edge. Processing is delegated to the worker.
subset = ['REASONING_APP_KEY','EMO_JWT_ISSUER','EMO_JWT_AUDIENCE','EMO_JWT_KID',
          'EMO_JWT_PRIVATE_KEY','EMO_SCREENING_DOCUMENT_ID','EMO_CUTOVER','EMO_SCALES_ENABLED']
write('g1-gateway.env',{
    **{k:app[k] for k in subset},**{k:v for k,v in stage.items() if k!='RING_HEALTH_BASE_URL'},
    'EMO_CHAT_ENABLED':'0','EMO_VOICE_ENABLED':'0','G1_ORIGIN':'https://81.31.245.115',
    'G1_SALT':salt,'G1_HASH':digest.hex()})
