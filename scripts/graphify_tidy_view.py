#!/usr/bin/env python3
"""Tampilan graphify yang rapi & deterministik untuk Anthel.

Masalah pada graph.html bawaan: 3006 node dengan physics forceAtlas2 menghasilkan
spaghetti, dan node import eksternal (numpy/os/json/sys/torch/pytest) selalu jadi
"god node" karena degree-nya besar -> jaringan terlihat mengalir lewat node sampah
yang tidak punya source_file.

Skrip ini:
  * membuang node tanpa source_file (import stdlib/pihak ketiga) kecuali --keep-external
  * membatasi ke node berderajat tertinggi (default 260) agar tetap terbaca
  * menata letak secara DETERMINISTIK: tiap komunitas dapat satu lingkaran,
    ditempatkan pada cincin; physics dimatikan -> posisi stabil antar-build
  * label hanya untuk node penting (derajat >= ambang atau hub komunitas)

Pemakaian:
  python scripts/graphify_tidy_view.py
  python scripts/graphify_tidy_view.py --top 400 --keep-external
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib

PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948",
    "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC", "#86BCB6", "#D37295",
    "#A0CBE8", "#FFBE7D", "#8CD17D", "#B6992D", "#F1CE63", "#499894",
]

CODE_EXT = (".py", ".js", ".ts", ".sh", ".bat", ".yaml", ".yml", ".json", ".toml")

# Komunitas sering dinamai menurut modul import yang dominan ("sys", "os", "torch")
# karena pelabel LLM melihat import itu sebagai konsep utama. Untuk tampilan yang
# bisa dibaca manusia, nama seperti itu diganti dengan berkas sumber anggotanya.
MODULE_NAMES = {
    "sys", "os", "json", "numpy", "np", "torch", "pathlib", "glob", "argparse",
    "pytest", "re", "time", "typing", "collections", "math", "subprocess",
    "shutil", "logging", "random", "pandas", "rasterio", "matplotlib", "pil",
    "tqdm", "yaml", "ndarray", "skipif", "itertools", "datetime", "warnings",
    "tempfile", "hashlib", "csv", "copy", "io", "functools", "dataclasses",
}
# nama Indonesia dari pelabel LLM yang tetap tidak informatif
GENERIC_NAMES = {"source package init", "data package init", "utils package init"}


def readable_group(members: list[dict], fallback: str) -> str:
    """Ganti nama komunitas yang cuma nama modul import dengan berkas sumbernya."""
    if fallback.strip().lower() not in MODULE_NAMES | GENERIC_NAMES:
        return fallback
    stems: collections.Counter[str] = collections.Counter()
    for m in members:
        src = (m.get("source_file") or "").replace("\\", "/")
        if src:
            stems[src.rsplit("/", 1)[-1]] += 1
    if not stems:
        return fallback
    stem, n = stems.most_common(1)[0]
    others = len(stems) - 1
    return f"{stem}" if others == 0 else f"{stem} +{others} berkas"


def load_graph(path: pathlib.Path) -> tuple[list[dict], list[dict]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get("nodes", []), raw.get("links", raw.get("edges", []))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="graphify-out/graph.json")
    ap.add_argument("--out", default="graphify-out/graph_tidy.html")
    ap.add_argument("--top", type=int, default=260, help="jumlah node maksimum yang digambar")
    ap.add_argument("--keep-external", action="store_true", help="jangan buang node tanpa source_file")
    ap.add_argument("--label-degree", type=int, default=3, help="derajat minimum agar label tampil")
    ap.add_argument("--title", default="Anthel — peta kode (rapi)")
    args = ap.parse_args()

    graph_path = pathlib.Path(args.graph)
    nodes, links = load_graph(graph_path)
    by_id = {n["id"]: n for n in nodes}

    degree: collections.Counter[str] = collections.Counter()
    for e in links:
        degree[e["source"]] += 1
        degree[e["target"]] += 1

    def is_external(n: dict) -> bool:
        return not (n.get("source_file") or "").strip()

    kept = [n for n in nodes if args.keep_external or not is_external(n)]
    kept.sort(key=lambda n: -degree[n["id"]])
    kept = kept[: args.top]
    keep_ids = {n["id"] for n in kept}

    # tiap komunitas = satu lingkaran; hub komunitas = node berderajat tertinggi
    raw_groups: dict[object, list[dict]] = collections.defaultdict(list)
    for n in kept:
        key = n.get("community")
        raw_groups[key if key is not None else (n.get("community_name") or "?")].append(n)

    groups: dict[str, list[dict]] = collections.defaultdict(list)
    id_to_group: dict[str, str] = {}
    for key, members in raw_groups.items():
        fallback = next((m.get("community_name") for m in members if m.get("community_name")),
                        f"Community {key}")
        gname = readable_group(members, str(fallback))
        groups[gname].extend(members)
        for m in members:
            id_to_group[m["id"]] = gname
    ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))

    # SATU LINGKARAN: tiap komunitas menempati satu busur (potongan lingkaran),
    # panjang busur proporsional jumlah anggotanya. Tidak ada physics/simulasi —
    # posisinya identik setiap kali dibangun, dan bentuknya selalu bulat.
    total = sum(len(mem) for _, mem in ordered)
    radius = max(240.0, total * 17.0 / (2 * math.pi))
    positions: dict[str, tuple[float, float]] = {}
    anchors: list[tuple[str, float, float]] = []          # (nama, sudut tengah, radius label)
    angle = -math.pi / 2                                   # mulai dari titik puncak
    for name, members in ordered:
        span = 2 * math.pi * len(members) / max(1, total)
        for j, m in enumerate(sorted(members, key=lambda x: -degree[x["id"]])):
            a = angle + span * (j + 0.5) / len(members)
            positions[m["id"]] = (radius * math.cos(a), radius * math.sin(a))
        anchors.append((name, angle + span / 2, radius + 52.0))
        angle += span

    max_deg = max((degree[n["id"]] for n in kept), default=1)
    # Label hanya untuk node paling terhubung (kuantil), bukan semua node — kalau
    # semua node diberi label, 260 label di 260 node = kembali berantakan.
    deg_sorted = sorted((degree[n["id"]] for n in kept))
    q_idx = min(len(deg_sorted) - 1, int(0.70 * len(deg_sorted)))
    label_cutoff = max(args.label_degree, deg_sorted[q_idx] if deg_sorted else 1)
    vis_nodes = []
    for n in kept:
        d = degree[n["id"]]
        x, y = positions[n["id"]]
        name = id_to_group[n["id"]]
        cidx = [nm for nm, *_ in anchors].index(name)
        src = (n.get("source_file") or "").strip()
        loc = (n.get("source_location") or "").strip()
        important = d >= label_cutoff
        vis_nodes.append(
            {
                "id": n["id"],
                "label": n.get("label") or n["id"].rsplit("_", 1)[-1],
                "x": round(x, 2),
                "y": round(y, 2),
                "size": round(7 + 22 * math.sqrt(d / max_deg), 2),
                "color": PALETTE[cidx % len(PALETTE)],
                "group": name,
                "degree": d,
                "file": f"{src}:{loc}" if src else "(tanpa source_file)",
                "font": {"color": "#e8e8f0", "size": 12, "strokeWidth": 3, "strokeColor": "#0f0f1a"},
                "_label_shown": bool(important),
            }
        )
    drawn_nodes = len(vis_nodes)
    # nama komunitas ditulis di luar lingkaran, di tengah busurnya
    for i, (name, mid, lr) in enumerate(anchors):
        vis_nodes.append({
            "id": f"__arc_{i}",
            "label": name,
            "x": round(lr * math.cos(mid), 2),
            "y": round(lr * math.sin(mid), 2),
            "size": 0,
            "color": {"background": "rgba(0,0,0,0)", "border": "rgba(0,0,0,0)"},
            "group": None,
            "degree": 0,
            "file": "",
            "is_label": True,
            "font": {"color": PALETTE[i % len(PALETTE)], "size": 14, "strokeWidth": 0},
            "_label_shown": True,
        })
    print(f"label ditampilkan untuk {sum(1 for v in vis_nodes if v['_label_shown'] and not v.get('is_label'))} node "
          f"(derajat >= {label_cutoff}); {len(anchors)} nama komunitas di luar lingkaran")

    vis_edges = [
        {"from": e["source"], "to": e["target"], "relation": e.get("relation", ""), "title": e.get("relation", "")}
        for e in links
        if e["source"] in keep_ids and e["target"] in keep_ids
    ]

    legend = [{"name": nm, "size": len(mem), "color": PALETTE[i % len(PALETTE)]}
              for i, (nm, mem) in enumerate(ordered)]

    html = _TEMPLATE.replace("__TITLE__", args.title).replace("__DATA__", json.dumps(
        {"nodes": vis_nodes, "edges": vis_edges, "legend": legend, "title": args.title,
         "total_nodes": len(nodes), "total_edges": len(links), "shown_nodes": drawn_nodes,
         "shown_edges": len(vis_edges)}, ensure_ascii=False))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"tulis {out} — {drawn_nodes} node ({args.top} maks) & {len(vis_edges)} koneksi digambar, "
          f"dari total {len(nodes)} node / {len(links)} edge; {len(ordered)} komunitas")
    return 0


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>__TITLE__</title>
<script src="https://unpkg.com/vis-network@9.1.6/standalone/umd/vis-network.min.js"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0f0f1a; color: #e0e0e0; font-family: "Segoe UI", system-ui, sans-serif;
         display: flex; height: 100vh; overflow: hidden; }
  #graph { flex: 1; }
  #side { width: 300px; background: #1a1a2e; border-left: 1px solid #2a2a4e;
          display: flex; flex-direction: column; overflow: hidden; }
  #head { padding: 14px; border-bottom: 1px solid #2a2a4e; }
  #head h1 { font-size: 15px; font-weight: 600; margin-bottom: 6px; }
  #head p { font-size: 11px; color: #999; line-height: 1.5; }
  #search { width: 100%; margin-top: 10px; background: #0f0f1a; border: 1px solid #3a3a5e;
            color: #e0e0e0; padding: 7px 10px; border-radius: 6px; font-size: 13px; outline: none; }
  #legend { overflow-y: auto; padding: 10px 14px; flex: 1; }
  .lg { display: flex; align-items: center; gap: 8px; padding: 5px 4px; border-radius: 5px;
        cursor: pointer; font-size: 12px; }
  .lg:hover { background: #232345; }
  .lg .dot { width: 11px; height: 11px; border-radius: 50%; flex: 0 0 auto; }
  .lg .cnt { margin-left: auto; color: #777; font-size: 11px; }
  #info { border-top: 1px solid #2a2a4e; padding: 12px 14px; min-height: 130px; font-size: 12px; }
  #info h2 { font-size: 13px; margin-bottom: 6px; }
  #info .kv { color: #9a9ab5; font-size: 11px; line-height: 1.6; word-break: break-all; }
  #info ul { margin: 8px 0 0 16px; color: #c9c9dd; }
  .hidden { opacity: .18; }
</style>
</head>
<body>
<div id="graph"></div>
<div id="side">
  <div id="head">
    <h1 id="ttl"></h1>
    <p id="stat"></p>
    <input id="search" placeholder="cari simbol / berkas…" autocomplete="off">
  </div>
  <div id="legend"></div>
  <div id="info"><h2>Pilih satu node</h2><div class="kv">Klik node untuk melihat berkas, baris, dan koneksinya.</div></div>
</div>
<script>
const DATA = __DATA__;
document.getElementById('ttl').textContent = DATA.title;
document.getElementById('stat').innerHTML =
  DATA.shown_nodes + ' node &middot; ' + DATA.shown_edges + ' koneksi digambar<br>' +
  '<span style="color:#666">disaring dari ' + DATA.total_nodes + ' node / ' + DATA.total_edges +
  ' edge; node import eksternal dibuang</span>';

const nodes = new vis.DataSet(DATA.nodes.map(n => ({
  id: n.id, label: n._label_shown ? n.label : '', title: n.is_label ? '' : n.label, x: n.x, y: n.y,
  size: n.size, shape: n.is_label ? 'text' : 'dot',
  color: { background: n.color, border: n.color, highlight: { background: '#fff', border: n.color } },
  font: n.font, group: n.group, degree: n.degree, file: n.file, raw_label: n.label, is_label: !!n.is_label
})));
const edges = new vis.DataSet(DATA.edges.map((e, i) => ({
  id: i, from: e.from, to: e.to, title: e.relation,
  color: { color: 'rgba(120,120,160,0.30)', highlight: '#ffffff' }, width: 0.7, arrows: 'to'
})));

const network = new vis.Network(document.getElementById('graph'),
  { nodes, edges },
  { physics: false, interaction: { hover: true, tooltipDelay: 120, navigationButtons: true, keyboard: true },
    nodes: { borderWidth: 1, shape: 'dot' },
    edges: { smooth: { enabled: false }, selectionWidth: 2 } });

network.once('afterDrawing', () => network.fit({ animation: false }));

document.getElementById('info').innerHTML = '<h2>Komunitas terbesar</h2><div class="kv">' +
  DATA.legend.slice(0, 5).map(l => '&bull; ' + l.name + ' (' + l.size + ')').join('<br>') + '</div>';

const hidden = new Set();
let selected = null;
function repaint() {
  nodes.update(DATA.nodes.filter(n => !n.is_label).map(n => ({
    id: n.id,
    hidden: hidden.has(n.group),
    opacity: selected ? (selected.has(n.id) ? 1 : 0.15) : 1,
    font: Object.assign({}, n.font, {
      color: selected && !selected.has(n.id) ? 'rgba(232,232,240,0.15)' : '#e8e8f0'
    })
  })));
}
document.getElementById('legend').innerHTML = DATA.legend.map((l, i) =>
  '<div class="lg" data-g="' + l.name.replace(/"/g, '&quot;') + '"><span class="dot" style="background:' +
  l.color + '"></span><span>' + l.name + '</span><span class="cnt">' + l.size + '</span></div>').join('');
document.querySelectorAll('.lg').forEach(el => el.addEventListener('click', () => {
  const g = el.dataset.g;
  if (hidden.has(g)) { hidden.delete(g); el.classList.remove('hidden'); }
  else { hidden.add(g); el.classList.add('hidden'); }
  repaint();
}));

document.getElementById('search').addEventListener('input', ev => {
  const q = ev.target.value.trim().toLowerCase();
  if (!q) { selected = null; repaint(); return; }
  const hits = DATA.nodes.filter(n => !n.is_label && (n.label + ' ' + n.file).toLowerCase().includes(q));
  selected = new Set(hits.map(n => n.id));
  repaint();
  if (hits.length) network.fit({ nodes: hits.map(n => n.id), animation: { duration: 400 } });
});

network.on('selectNode', p => {
  const id = p.nodes[0];
  const n = nodes.get(id);
  const nb = network.getConnectedNodes(id);
  const labs = nb.map(x => nodes.get(x).raw_label).sort((a, b) => a.localeCompare(b));
  document.getElementById('info').innerHTML = '<h2>' + n.raw_label + '</h2>' +
    '<div class="kv">komunitas: ' + n.group + '<br>derajat: ' + n.degree + '<br>berkas: ' + n.file + '</div>' +
    '<div class="kv" style="margin-top:8px">koneksi (' + nb.length + '):</div><ul>' +
    labs.slice(0, 14).map(t => '<li>' + t + '</li>').join('') +
    (labs.length > 14 ? '<li style="color:#777">… +' + (labs.length - 14) + ' lagi</li>' : '') + '</ul>';
});
network.on('deselectNode', () => {
  selected = null; repaint();
  document.getElementById('info').innerHTML = '<h2>Pilih satu node</h2><div class="kv">Klik node untuk melihat berkas, baris, dan koneksinya.</div>';
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    raise SystemExit(main())