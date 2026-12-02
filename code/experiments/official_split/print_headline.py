"""Print the headline numbers from official_goh_gohc_results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
d = json.loads((ROOT / "analysis" / "official_split" /
                "official_goh_gohc_results.json").read_text(encoding="utf-8"))


def m(x):
    c = x["coverage"]
    return (f"cov={x['metrics']['accuracy']:.4f} "
            f"({x['metrics']['correct']}/{x['metrics']['total']}) "
            f"full={c['accuracy_full_denominator_abstain_wrong']:.4f}")


print("coverage:", json.dumps(d["candidate_coverage"], ensure_ascii=False))
for sp in ("val", "test"):
    print(sp, "top1", m({"metrics": d["baselines"][sp]["mllm_top1"],
                         "coverage": d["baselines"][sp]["mllm_top1"]["coverage"]}))
    print(sp, "pooling", d["baselines"][sp]["album_top3_pooling"]["metrics"],
          d["baselines"][sp]["album_top3_pooling"]["coverage"])
for name in ("rank_only", "proxy_reliability"):
    v = d["gohc"][name]
    c = v["cycle"]
    print("===", name)
    print(" rules", c["rules"], "order", c["rule_order_hist"])
    print(" path_coverage", c["path_coverage"])
    print(" selected profile", c["selected"]["profile_config"])
    print(" selected rerank", c["selected"]["rerank_config"])
    print(" val selected cycle", m(c["val"]), c["val"]["shift"])
    print(" test selected cycle", m(c["test"]), c["test"]["shift"],
          c["test"]["bootstrap"])
    print(" test frozen cycle", m(c["frozen_config"]["test"]),
          c["frozen_config"]["test"]["shift"], c["frozen_config"]["test"]["bootstrap"])
    print(" frozen profile", c["frozen_config"]["profile_config"])
    print(" frozen rerank", c["frozen_config"]["rerank_config"])
    print(" val frozen cycle", m(c["frozen_config"]["val"]))
    print(" related coverage", v["related"]["related_coverage"])
    print(" related selected val", v["related"]["val"]["metrics"])
    print(" related selected test", m(v["related"]["test"]), v["related"]["test"]["shift"])
    print(" related frozen test", m(v["related"]["frozen"]["test"]),
          v["related"]["frozen"]["test"]["shift"])
    print(" union val catalog", [(x["strategy"], round(x["accuracy"], 4),
                                  x["fix_edges"], x["break_edges"])
                                 for x in v["union"]["val_catalog"]])
    for k in ("selected", "frozen_exclusive_union"):
        u = v["union"][k]
        print(" union", k, "test", m(u), u["shift"], u["bootstrap"],
              "| val", v["union"][k + "_val"]["metrics"]["accuracy"])
    print(" goh val/test", d["goh"][name]["val"]["metrics"],
          d["goh"][name]["test"]["metrics"])
