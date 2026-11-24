"""Tangkap GUI: halaman penuh + area hasil SR (via CDP)."""
import base64
import json
import os
import time
import urllib.request

import websocket

ROOT = r"G:\TA\Anthel"
OUT_FULL = os.path.join(ROOT, "results", "figures", "gui_penuh.png")
OUT_SR = os.path.join(ROOT, "results", "figures", "gui_hasil_sr.png")

d = json.load(urllib.request.urlopen("http://127.0.0.1:9222/json", timeout=5))
t = [x for x in d if x.get("type") == "page" and "8501" in x.get("url", "")][0]
ws = websocket.create_connection(t["webSocketDebuggerUrl"], timeout=90)
_i = 0


def call(m, **p):
    global _i
    _i += 1
    ws.send(json.dumps({"id": _i, "method": m, "params": p}))
    while True:
        r = json.loads(ws.recv())
        if r.get("id") == _i:
            if "error" in r:
                raise RuntimeError(r["error"])
            return r.get("result", {})


def js(e):
    return call("Runtime.evaluate", expression=e, returnByValue=True,
                awaitPromise=True).get("result", {}).get("value")


def shot(path, clip=None):
    p = {"format": "png"}
    if clip:
        p["clip"] = clip
        p["captureBeyondViewport"] = True
    data = call("Page.captureScreenshot", **p)["data"]
    open(path, "wb").write(base64.b64decode(data))
    print("simpan", path, os.path.getsize(path) // 1024, "KB")


m = call("Page.getLayoutMetrics")
css = m.get("cssContentSize") or m.get("contentSize")
print("ukuran halaman CSS:", css)

h = min(css["height"], 9000)
shot(OUT_FULL, {"x": 0, "y": 0, "width": css["width"], "height": h, "scale": 0.75})

ok = js("""(() => {
  const all = Array.from(document.querySelectorAll('h1,h2,h3,p,div'));
  const el = all.find(e => (e.innerText||'').trim().startsWith('Hasil super-resolution'));
  if (!el) return false;
  el.scrollIntoView({block: 'start'});
  return true; })()""")
print("scroll ke hasil SR:", ok)
time.sleep(3)
js("window.scrollBy(0, -180)")
time.sleep(2)
shot(OUT_SR)