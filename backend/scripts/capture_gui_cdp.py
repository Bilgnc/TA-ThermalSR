"""Ambil tangkapan layar GUI lengkap (termasuk hasil SR) lewat Chrome DevTools.

Membuka localhost:8501 yang sudah berjalan, mencari tombol proses SR, mengkliknya,
menunggu, lalu menangkap seluruh halaman (bukan hanya viewport).
Keluaran: results/figures/gui_hasil_sr.png
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.request

import websocket

ROOT = r"G:\TA\Anthel"
OUT = os.path.join(ROOT, "results", "figures", "gui_hasil_sr.png")


def target():
    for _ in range(30):
        try:
            d = json.load(urllib.request.urlopen("http://127.0.0.1:9222/json", timeout=3))
            for t in d:
                if t.get("type") == "page" and "8501" in t.get("url", ""):
                    return t
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("target Chrome tidak ditemukan")


class CDP:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, timeout=90)
        self.i = 0

    def call(self, method, **params):
        self.i += 1
        self.ws.send(json.dumps({"id": self.i, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.i:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True,
                      awaitPromise=True)
        return r.get("result", {}).get("value")

    def shot(self, path, full=True):
        params = {"format": "png", "captureBeyondViewport": full}
        if full:
            m = self.call("Page.getLayoutMetrics")
            css = m.get("cssContentSize") or m.get("contentSize")
            params["clip"] = {"x": 0, "y": 0, "width": css["width"],
                              "height": min(css["height"], 6000), "scale": 1}
        data = self.call("Page.captureScreenshot", **params)["data"]
        with open(path, "wb") as f:
            f.write(base64.b64decode(data))
        return path


def main() -> int:
    t = target()
    c = CDP(t["webSocketDebuggerUrl"])
    c.call("Page.enable")
    c.call("Runtime.enable")
    print("terhubung:", t["url"])

    # tunggu Streamlit selesai render
    for _ in range(40):
        n = c.js("document.querySelectorAll('button').length") or 0
        if n:
            break
        time.sleep(1)
    time.sleep(4)

    labels = c.js("Array.from(document.querySelectorAll('button')).map(b => b.innerText.trim())")
    print("tombol:", labels)

    # klik tombol yang menjalankan SR / proses
    for kata in ("Jalankan", "Proses", "Hitung", "SR"):
        idx = c.js(f"""(() => {{
            const bs = Array.from(document.querySelectorAll('button'));
            const i = bs.findIndex(b => (b.innerText||'').toLowerCase().includes({json.dumps(kata.lower())}));
            if (i >= 0) {{ bs[i].click(); return i; }}
            return -1; }})()""")
        if idx is not None and idx >= 0:
            print(f"klik tombol index {idx} (kata '{kata}')")
            break
    time.sleep(1)

    # tunggu tombol berubah dari disabled / spinner hilang
    for _ in range(60):
        running = c.js("document.body.innerText.includes('Running') || document.body.innerText.includes('Menganalisis')")
        if not running:
            break
        time.sleep(2)
    time.sleep(6)

    # gulir ke bawah agar panel hasil ikut terpotong
    c.js("window.scrollTo(0, 0)")
    time.sleep(1)
    hasil = c.js("document.body.innerText.length")
    print("panjang teks halaman:", hasil)
    print("ada kata 'Hasil':", c.js("document.body.innerText.includes('Hasil')"))
    print("ada 'Sebelum'/'Sesudah':", c.js("document.body.innerText.includes('Sebelum')"))

    c.shot(OUT)
    print("tersimpan:", OUT, os.path.getsize(OUT), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())