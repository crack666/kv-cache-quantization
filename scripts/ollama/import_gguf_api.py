#!/usr/bin/env python3
"""GGUF-Dateien von der Windows-Seite per Ollama-API importieren.

Warum ueber die API: Die GGUFs liegen auf einem Windows-Laufwerk (A:), das
weder die Produktions- noch die Bench-Instanz eingehaengt hat. Ein zusaetzlicher
Mount hiesse Container neu erzeugen. Die API nimmt die Dateien stattdessen als
Blobs entgegen (POST /api/blobs/<digest>) und baut daraus das Modell
(POST /api/create). Ein Split-GGUF wird als mehrere Dateien uebergeben, ein
mmproj als weitere Datei; Ollama ordnet sie ueber die GGUF-Metadaten zu.

Der SHA256 wird aus einer HF-Dateiliste gelesen (``lfs.oid``), sonst berechnet.

Aufruf:
    python import_gguf_api.py --host http://127.0.0.1:11435 \
        --name qwen4-ud:35b-a3b-q4_K_XL \
        --hf-tree tree.json --base A:/ai-models/qwen4/Qwen4-35B-A3B-GGUF \
        --file UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
        --file UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
        --file mmproj-F16.gguf \
        --renderer qwen4 --parser qwen4 \
        --param temperature=1 --param top_p=0.95 --param top_k=20 \
        --param min_p=0 --param presence_penalty=0 --param repeat_penalty=1 \
        --param draft_num_predict=4
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.parse


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def conn_for(host: str) -> http.client.HTTPConnection:
    u = urllib.parse.urlparse(host)
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)


def blob_exists(host: str, digest: str) -> bool:
    c = conn_for(host)
    c.request("HEAD", f"/api/blobs/sha256:{digest}")
    r = c.getresponse()
    r.read()
    return r.status == 200


def upload(host: str, path: str, digest: str) -> None:
    size = os.path.getsize(path)
    c = conn_for(host)
    c.putrequest("POST", f"/api/blobs/sha256:{digest}")
    c.putheader("Content-Length", str(size))
    c.endheaders()
    sent, t0, last = 0, time.time(), 0.0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(8 << 20)
            if not b:
                break
            c.send(b)
            sent += len(b)
            if time.time() - last > 15:
                last = time.time()
                print(f"    {sent / 1e9:6.2f}/{size / 1e9:.2f} GB, "
                      f"{sent / 1e6 / max(1e-9, last - t0):.0f} MB/s", flush=True)
    r = c.getresponse()
    body = r.read().decode(errors="replace")
    if r.status not in (200, 201):
        raise RuntimeError(f"Upload {path}: HTTP {r.status} {body[:300]}")
    print(f"    hochgeladen in {time.time() - t0:.0f} s", flush=True)


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="http://127.0.0.1:11435")
    p.add_argument("--name", required=True)
    p.add_argument("--base", required=True, help="Ordner, relativ zu dem --file gilt")
    p.add_argument("--file", action="append", required=True)
    p.add_argument("--hf-tree", help="HF-Dateiliste (api/models/<repo>/tree/main?recursive=true)")
    p.add_argument("--renderer")
    p.add_argument("--parser")
    p.add_argument("--param", action="append", default=[], help="name=wert")
    args = p.parse_args()

    oids = {}
    if args.hf_tree:
        for f in json.load(open(args.hf_tree, encoding="utf-8")):
            if f.get("type") == "file" and f.get("lfs"):
                oids[f["path"]] = f["lfs"]["oid"]

    files = {}
    for rel in args.file:
        path = os.path.join(args.base, *rel.split("/"))
        digest = oids.get(rel)
        if not digest:
            print(f"  SHA256 berechnen: {rel}", flush=True)
            digest = sha256_of(path)
        name = os.path.basename(rel)
        if blob_exists(args.host, digest):
            print(f"  vorhanden: {name}", flush=True)
        else:
            print(f"  lade hoch: {name} ({os.path.getsize(path) / 1e9:.2f} GB)", flush=True)
            upload(args.host, path, digest)
        files[name] = f"sha256:{digest}"

    req = {"model": args.name, "files": files, "stream": False}
    if args.renderer:
        req["renderer"] = args.renderer
    if args.parser:
        req["parser"] = args.parser
    if args.param:
        req["parameters"] = {k: parse_value(v) for k, v in (x.split("=", 1) for x in args.param)}

    c = conn_for(args.host)
    c.request("POST", "/api/create", body=json.dumps(req), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    body = r.read().decode(errors="replace")
    print(f"  create: HTTP {r.status} {body[:300]}", flush=True)
    return 0 if r.status == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
