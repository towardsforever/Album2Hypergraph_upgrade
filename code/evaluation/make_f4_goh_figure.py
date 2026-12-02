"""F4 可视化：真实相册的 GoH 结构（验证图）。

相册 72157637591251265（6 照片 / 4 冲突 / 16 三角链）：
  Panel A: 照片层——证据超边（绿实线，粗细=权重）、冲突超边（红虚线）、连通组包络
  Panel B: 照片内层——人物-关系图 + 触发规则的三角链高亮
输出：outputs/figures/F4_goh_structure.png
"""
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "Album2Hypergraph_v2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Polygon

from config import settings
from config.label_maps import LABEL_TO_STR_PIPA
from graph.evidence_filter import load_photo_graphs
from graph.hyperedge_scorer import score_fn
from graph.hypergraph_builder import build_dual_hyperedges

ALBUM = "72157637591251265"


def main():
    graphs = load_photo_graphs()
    photos = graphs[ALBUM]
    with open(settings.OUTPUTS_DIR / "phase3" / "scorer_model.pkl", "rb") as f:
        model = pickle.load(f)
    fn = score_fn(model)
    dual = build_dual_hyperedges(photos, scorer=fn)

    tri_index = json.load(open(settings.OUTPUTS_DIR / "phase3" / "memory" / "triangle_index.json",
                               encoding="utf-8"))
    conf_index = json.load(open(settings.OUTPUTS_DIR / "phase3" / "memory" / "conflict_index.json",
                                encoding="utf-8"))
    tris = tri_index.get(ALBUM, [])
    confs = [c for c in conf_index["inconsistent_pairs"] if c["album"] == ALBUM]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5))

    # ---------- Panel A：照片层 ----------
    pids = sorted(photos.keys())
    pos = nx.circular_layout(nx.Graph([(p, q) for p in pids for q in pids if p < q] or [(p, p) for p in pids]))
    G = nx.Graph()
    G.add_nodes_from(pids)
    sizes = []
    for pid in pids:
        n_persons = len(photos[pid]["persons"])
        sizes.append(900 + 900 * n_persons)
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color="#dbeafe",
                           edgecolors="#1d4ed8", linewidths=1.5, ax=ax1)
    nx.draw_networkx_labels(G, pos, labels={p: f"P{i+1}" for i, p in enumerate(pids)},
                            font_size=9, font_weight="bold", ax=ax1)
    # Draw each genuine hyperedge as a translucent polygon around all members.
    for he in dual["evidence"]:
        pts = np.array([pos[p] for p in he["photos"]])
        if len(pts) >= 3:
            center = pts.mean(axis=0)
            order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
            poly = Polygon(pts[order], closed=True, facecolor="#86efac",
                           edgecolor="#16a34a", linewidth=1.2 + 2.0 * he["weight"],
                           alpha=0.18, zorder=0)
            ax1.add_patch(poly)
    for he in dual["conflict"]:
        pts = np.array([pos[p] for p in he["photos"]])
        if len(pts) >= 3:
            center = pts.mean(axis=0)
            order = np.argsort(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
            poly = Polygon(pts[order], closed=True, fill=False,
                           edgecolor="#dc2626", linewidth=1.5, linestyle="--",
                           alpha=0.85, zorder=1)
            ax1.add_patch(poly)
    # 冲突标注
    conf_pairs = {tuple(sorted(c["pair"])): c for c in confs}
    ax1.set_title(f"(a) Photo level: album {ALBUM}\n"
                  f"green = multi-photo evidence hyperedge, "
                  f"red dashed = conflict hyperedge ({len(dual['conflict'])})",
                  fontsize=11)
    ax1.axis("off")
    ax1.legend(handles=[
        plt.Line2D([0], [0], color="#16a34a", lw=3, label="multi-photo evidence hyperedge"),
        plt.Line2D([0], [0], color="#dc2626", lw=2, ls="--", label="conflict hyperedge"),
    ], loc="lower left", fontsize=9)

    # ---------- Panel B：照片内层（选包含完整三角链的照片） ----------
    def tri_edges_in(pid):
        pd = photos[pid]
        best = None
        for t in tris:
            ps = t["persons"]
            es = [tuple(sorted((ps[0], ps[1]))), tuple(sorted((ps[1], ps[2]))), tuple(sorted((ps[0], ps[2])))]
            if all(e in pd["pairs"] for e in es):
                best = set(ps)
                break
        return best

    conf_photo, tri_persons = None, set()
    for pid in sorted(photos.keys(), key=lambda p: -len(photos[p]["persons"])):
        tp = tri_edges_in(pid)
        if tp:
            conf_photo, tri_persons = pid, tp
            break
    if conf_photo is None:
        conf_photo = max(pids, key=lambda p: len(photos[p]["persons"]))
    pdata = photos[conf_photo]
    persons = sorted(pdata["persons"])
    G2 = nx.Graph()
    G2.add_nodes_from(persons)
    for pk, rec in pdata["pairs"].items():
        rel = rec["rel"] if rec["rel"] in set(LABEL_TO_STR_PIPA.values()) else "?"
        G2.add_edge(pk[0], pk[1], rel=rel)
    pos2 = nx.spring_layout(G2, seed=42, k=1.6)
    nx.draw_networkx_nodes(G2, pos2, node_size=1100, node_color="#fef3c7",
                           edgecolors="#b45309", linewidths=1.5, ax=ax2)
    nx.draw_networkx_labels(G2, pos2, labels={p: p for p in persons}, font_size=8, ax=ax2)
    # 三角链高亮（tri_persons 由照片选择块确定）
    for (u, v, data) in G2.edges(data=True):
        is_conf = tuple(sorted((u, v))) in conf_pairs
        in_tri = u in tri_persons and v in tri_persons
        color = "#dc2626" if is_conf else ("#7c3aed" if in_tri else "#64748b")
        style = "dashed" if is_conf else "solid"
        nx.draw_networkx_edges(G2, pos2, edgelist=[(u, v)], width=2.4 if (is_conf or in_tri) else 1.2,
                               edge_color=color, style=style, ax=ax2)
        nx.draw_networkx_edge_labels(
            G2, pos2, edge_labels={(u, v): data["rel"]},
            font_size=7, font_color=color, ax=ax2)
    ax2.set_title(f"(b) Within-photo level: photo P{pids.index(conf_photo)+1}\n"
                  f"red dashed = conflicting pair across photos; purple = triangle chain firing a rule",
                  fontsize=11)
    ax2.axis("off")

    fig.suptitle("Graph-of-Hypergraph memory of one real album (PIPA)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = settings.OUTPUTS_DIR / "figures" / "F4_goh_structure.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"照片数 {len(pids)}  证据边 {len(dual['evidence'])}  冲突边 {len(dual['conflict'])}  "
          f"三角链 {len(tris)}  冲突pair {len(confs)}")
    print(f"保存 -> {out_path}")


if __name__ == "__main__":
    main()
