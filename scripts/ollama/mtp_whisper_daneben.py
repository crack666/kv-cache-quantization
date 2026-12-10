"""Qwen4 ohne und mit MTP neben Whisper turbo auf der GPU (kv-cache-quantization#7, 10.12.2026).

Uebernimmt post/ps/smi/M/P/TOR aus mtp_tiefe_qwen4.py (alles vor dem Tor-Aufruf), startet je
Rechentyp einen Wegwerf-Container aus ai-stack-whisper:local mit whisper_bench.py und misst Qwen4
allein und mit Whisper daneben. AUDIO_DIR braucht a.wav, b.wav, c.wav (am 10.12.2026 drei
Jarvis-Aufnahmen, nicht im Repo: Stimme des Menschen).
Aufruf:  set AUDIO_DIR=... && python mtp_whisper_daneben.py mtp_tiefe_qwen4.py
"""
import re,subprocess,time,sys
src=open(sys.argv[1],encoding="utf-8").read().split("r=subprocess.run(TOR")[0]; exec(src)
import os
S=os.environ["AUDIO_DIR"].replace("\\","/")  # Ordner mit a/b/c.wav und whisper_bench.py als bench.py
def mem():
  q="$a=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory|sort DedicatedUsage -Desc|select -First 1; '{0:N0} dediziert, {1:N0} ausgelagert/geteilt' -f ($a.DedicatedUsage/1MB),($a.SharedUsage/1MB)"
  return "smi "+smi()+" | Windows "+subprocess.run(["powershell","-NoProfile","-c",q],capture_output=True,text=True).stdout.strip()
def qwen(n,t):
  a=post("/api/chat",{"model":M,"messages":[{"role":"user","content":P["deutsch"]+" "*t}],"think":"high","stream":False,"options":{"num_ctx":262144,"draft_num_predict":n,"num_predict":600,"seed":7},"keep_alive":"4m"}); return f"{a['eval_count']/a['eval_duration']*1e9:.1f} tok/s"
r=subprocess.run(TOR,capture_output=True,text=True); print("Tor:",r.stdout.strip())
if r.returncode or ps(): raise SystemExit("nicht frei")
subprocess.run(TOR+["reservieren","-Von","claude-mtp-probe","-Grund","Qwen4 ohne MTP neben Whisper","-Minuten","9"],capture_output=True)
try:
  print("leer:",mem())
  for n in (0,4):
    print(f"--- n={n}: qwen allein",qwen(n,0),mem(),flush=True)
    for ct in ("int8_float16","float16"):
      subprocess.run(["docker","run","-d","--name","sttprobe","--gpus","all","-v","ai-stack_whisper_cache:/cache/hf","-v",S+":/s","--entrypoint","sh","ai-stack-whisper:local","-c",f"python /s/bench.py cuda {ct} 4 5; sleep 1"],capture_output=True)
      for i in range(60):
        l=subprocess.run(["docker","logs","sttprobe"],capture_output=True,text=True,encoding="utf-8",errors="replace"); l=l.stdout+l.stderr
        if "laden=" in l or "Error" in l: break
        time.sleep(1)
      print("whisper",l.strip().splitlines()[-1][:330] if l.strip() else "keine Ausgabe"); print("   beide geladen:",mem(),flush=True)
      print("   qwen mit Whisper daneben",qwen(n,1 if ct=="float16" else 2),flush=True)
      subprocess.run(["docker","rm","-f","sttprobe"],capture_output=True)
    
finally:
  subprocess.run(["docker","rm","-f","sttprobe"],capture_output=True)
  post("/api/generate",{"model":M,"keep_alive":0}); print(subprocess.run(TOR+["freigeben","-Von","claude-mtp-probe"],capture_output=True,text=True).stdout.strip())
