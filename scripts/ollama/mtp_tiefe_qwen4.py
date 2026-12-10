"""MTP-Tiefe fuer Qwen4-35B-A3B in Produktions-Ollama messen (kv-cache-quantization#7, 10.12.2026).

Laeuft gegen Ollama auf :11434, fragt vorher das GPU-Tor und reserviert 12 min. Je Tiefe
draft_num_predict 4/2/1/0 zwei Prompts aus ai-stack (Code ~2,3k Token, deutscher Text ~7,9k Token),
900 Token Ausgabe, think high. Akzeptanz kommt aus `docker logs ollama-container`: die LETZTE
Zeile je Lauf gehoert zu ihm, die davor zum Aufwaermen oder zum vorigen Lauf.
Aufruf (Windows, Python mit Zugriff auf docker und nvidia-smi):  python mtp_tiefe_qwen4.py
Ergebnis: results/qwen4_probe/raw/mtp_20261210.txt, Einordnung FINDINGS.md § 2.1.
"""
import json,subprocess,time,urllib.request as u
M="qwen4-ud:35b-a3b-ctx256k-denken"; TOR=["powershell","-NoProfile","-File","D:/ai/CrackAgent/gpu-tor.ps1"]
def post(p,d,t=300): return json.load(u.urlopen(u.Request("http://127.0.0.1:11434"+p,json.dumps(d).encode(),{"Content-Type":"application/json"}),timeout=t))
def ps(): return json.load(u.urlopen("http://127.0.0.1:11434/api/ps"))["models"]
def smi(): return subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip()
code=open("D:/ai/ai-stack/tools/whisper/server.py",encoding="utf-8").read()
doc=open("D:/ai/ai-stack/docs/LITELLM_GPU_TOR.md",encoding="utf-8").read()[:24000]
P={"code":code+"\n\nErweitere diesen Dienst um einen Endpunkt /v1/audio/translations und gib die ganze Datei aus.",
   "deutsch":doc+"\n\nErklaere einem neuen Kollegen ausfuehrlich auf Deutsch, wie das GPU-Tor funktioniert und welche Fallen es gibt."}
r=subprocess.run(TOR,capture_output=True,text=True); print("Tor:",r.stdout.strip())
if r.returncode or ps(): raise SystemExit("nicht frei")
print(subprocess.run(TOR+["reservieren","-Von","claude-mtp-probe","-Grund","MTP-Tiefe Qwen4 messen","-Minuten","12"],capture_output=True,text=True).stdout.strip())
start=time.time()
try:
  for n in (4,2,1,0):
    if time.time()-start>480: print("Zeit um"); break
    o={"num_ctx":262144,"draft_num_predict":n,"num_predict":900,"seed":7}
    post("/api/generate",{"model":M,"prompt":"Hallo","stream":False,"options":{**o,"num_predict":60},"keep_alive":"3m"})
    for k,p in P.items():
      t0=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(time.time()-1))
      a=post("/api/chat",{"model":M,"messages":[{"role":"user","content":p}],"think":"high","stream":False,"options":o,"keep_alive":"3m"})
      log=subprocess.run(["docker","logs","ollama-container","--since",t0],capture_output=True,text=True,encoding="utf-8",errors="replace"); L=(log.stdout+log.stderr).splitlines()
      acc=[l.split("|")[-1].strip() for l in L if "draft acceptance" in l or "acc per pos" in l]
      print(f"n={n} {k}: prompt={a['prompt_eval_count']} out={a['eval_count']} {a['eval_count']/a['eval_duration']*1e9:.1f} tok/s Karte={smi()} {acc}",flush=True)
finally:
  post("/api/generate",{"model":M,"keep_alive":0})
  print(subprocess.run(TOR+["freigeben","-Von","claude-mtp-probe"],capture_output=True,text=True).stdout.strip())
