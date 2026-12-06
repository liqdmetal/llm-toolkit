import json,time,urllib.request
BASE="http://127.0.0.1:18451"
def build(nch,code):
    line="The archive room was quiet. Box %d held invoices from the northern depot, filed by quarter and stamped.\n"
    n=int(nch/100)
    out=[]
    for i in range(n):
        if i==int(n*0.6): out.append("SPECIAL RECORD: the vault code is %s.\n" % code)
        out.append(line % i)
    return "".join(out)
def ask(prompt,mt=48,timeout=2400):
    body=json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":mt,"temperature":0,"stream":True}).encode()
    req=urllib.request.Request(BASE+"/v1/chat/completions",body,{"Content-Type":"application/json"})
    t0=time.time(); ttft=None; text=""
    for raw in urllib.request.urlopen(req,timeout=timeout):
        s=raw.decode("utf-8","replace").strip()
        if not s.startswith("data:"): continue
        p=s[5:].strip()
        try: d=json.loads(p)
        except: continue
        dl=d.get("choices",[{}])[0].get("delta",{})
        c=dl.get("content") or dl.get("reasoning_content") or ""
        if c and ttft is None: ttft=time.time()-t0
        text+=c
    return ttft,time.time()-t0,text
code="7-42-91-5"
for ntok in [1000,8000,32000,128000,240000]:
    p=build(ntok*4,code)
    ttft,tot,txt=ask(p)
    ok=code.replace("-","") in txt.replace("-","")
    d=(tot-(ttft or tot)) or 0.001
    print("depth %6d | ttft %6.1fs | total %6.1fs | %.1f tok/s | recall %s | %s" % (ntok,ttft or -1,tot,len(txt)/4/d,"OK" if ok else "MISS",txt[:50].replace("\n"," ")),flush=True)
