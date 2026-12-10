"""faster-whisper large-v3-turbo messen, laeuft IM Container ai-stack-whisper:local (kv-cache-quantization#7).

Argumente: geraet (cpu|cuda) rechentyp threads beam [text]. Erwartet /s/a.wav, b.wav, c.wav und
die Gewichte in /cache/hf (Volume ai-stack_whisper_cache).
"""
import sys,time,resource
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
import numpy as np
dev,ct,th,beam=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
t=time.time(); m=WhisperModel("large-v3-turbo",device=dev,compute_type=ct,cpu_threads=th,download_root="/cache/hf",local_files_only=True); L=time.time()-t
A={k:decode_audio(f"/s/{k}.wav") for k in "abc"}
A["lang"]=np.concatenate([A["a"],A["c"],A["a"],A["c"],A["a"],A["c"]])
def run(x):
    t=time.time(); s,_=m.transcribe(x,language="de",beam_size=beam,vad_filter=True); s="".join(i.text for i in s); return time.time()-t,s
run(A["a"])
out=[]
for k,x in A.items():
    c0=time.process_time(); d,s=min(run(x) for _ in range(2)); c=(time.process_time()-c0)/2
    out.append(f"{k} {len(x)/16000:.1f}s->{d:.2f}s (Kerne {c/d:.1f})")
    if len(sys.argv)>5 and k!="lang": print("   TEXT",k,s)
print(f"{dev} {ct} threads={th} beam={beam} laden={L:.1f}s rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f}GB | "+" | ".join(out),flush=True)
if dev=="cuda": time.sleep(60)
