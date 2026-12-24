"""Opt-in explanation of a synthetic calendar label. No clinical content, prompts or IDs from clients."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import build_opener, HTTPRedirectHandler, Request

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def explain(days):
    weeks, remainder = divmod(days, 7)
    model = os.environ['LLM_MODEL']
    # Select and verify a constrained explanation. No arbitrary model text reaches the UI.
    body = {
        "model": model, "max_tokens": 400, "temperature": 0.1, "thinking":{"type":"disabled"},
        "response_format":{"type":"json_object"},
        "messages":[
            {"role":"system","content":"Разбери метку учебного календаря. Верни JSON с целыми weeks и days (полные недели и остаток дней), total (всего дней), и пояснением meaning из списка exact_weeks, weeks_plus_days. Если остаток нулевой, выбери exact_weeks. Только JSON."},
            {"role":"user","content":f"{weeks}+{remainder}"},
        ],
    }
    request = Request(os.environ['LLM_BASE_URL'].rstrip('/')+'/chat/completions',
        data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+os.environ['LLM_API_KEY']})
    with build_opener(NoRedirect).open(request,timeout=18) as response:
        choice = json.loads(response.read(65536))['choices'][0]
    raw = json.loads(choice['message']['content'])
    if choice['finish_reason']!='stop' or raw != dict(weeks=weeks,days=remainder,total=days,
                        meaning='weeks_plus_days' if remainder else 'exact_weeks'):
        raise ValueError('invalid result')
    text=f"Число до плюса показывает полные недели ({weeks})"
    text+=f", после плюса — ещё {remainder} дн." if remainder else ". Следующая неделя только началась."
    text+=f" От первого дня последней менструации прошло {days} дн."
    return {'model':model, 'text':text, 'verified':True, 'clinical':False}

class Endpoint(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass
    def do_POST(self):
        try:
            if self.path!='/label' or not 1<=int(self.headers['content-length'])<=32:
                raise ValueError
            days = json.loads(self.rfile.read(int(self.headers['content-length'])))['days']
            if type(days) is not int or not 0<=days<=293:
                raise ValueError
            output=json.dumps(explain(days)).encode()
        except Exception:
            self.send_response(502)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(output)

if __name__=='__main__':
    HTTPServer(('0.0.0.0',8030),Endpoint).serve_forever()
