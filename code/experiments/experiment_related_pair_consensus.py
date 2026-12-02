"""Single-source broad retrieval probe: related-pair GoH consensus.

Only pair records sharing one endpoint with the query are retrieved. Their
GoH distributions are averaged and added with one small validation-selected
weight. No triangle/path/conflict/text evidence is used, and test labels are
never used for selection.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "Album2Hypergraph_v2" / "experiments"
for p in (ROOT, ROOT / "Album2Hypergraph_v2", EXP):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from config import settings
from l0_pipeline import load_test_edges
import experiment_candidate_hypergraph_selective as selective

def _setup():
    graphs = selective.ch.load_photo_graphs()
    data = selective.ch._build_nodes(graphs, mode="top3")
    data["_index"] = selective.ch._prepare_index(data)
    pair_records = selective.ch._records_by_pair(graphs)
    splits = selective.ch._load_splits(); sets = {k:set(splits[k]) for k in ("train","val","test")}
    xtr,ytr,_ = selective.ch._feature_matrix(data,"hypergraph",sets["train"])
    xva,yva,_ = selective.ch._feature_matrix(data,"hypergraph",sets["val"])
    clf,_,_ = selective.ch._fit_reliability(xtr,ytr,xva,yva)
    traced={}
    for name in ("train", "val", "test"):
        rho=selective.ch._node_reliability_map(clf,data,"hypergraph",sets[name])
        traced[name]=selective._pair_trace(data,rho,pair_records,load_test_edges(sets[name]),mode="top3")
    return traced

def _consensus(rows, retrieval_limit=4):
    by_album=defaultdict(dict)
    for (album,pair),row in rows.items(): by_album[album][tuple(pair)]=row
    out={}
    for key,row in rows.items():
        album,pair=key; neighbours=[]
        for other_pk,other in by_album[album].items():
            if other_pk==pair or not (set(pair)&set(other_pk)): continue
            neighbours.append(other)
        neighbours.sort(key=lambda r:(-float(r.get("hyper_top",0.0)), -int(r.get("n_photos",0))))
        # Keep the retrieval package compact: top four related pairs only.
        neighbours=neighbours[:retrieval_limit]
        scores=defaultdict(float)
        for other in neighbours:
            for label,value in (other.get("hyper_scores") or {}).items(): scores[int(label)] += float(value)
        total=sum(scores.values()) or 1.0
        scores={k:v/total for k,v in scores.items()}
        out[key]={**row,"related_consensus":scores,"related_count":len(neighbours)}
    return out

def _apply(rows,gamma,margin_limit=0.2):
    out={}; fixed=broken=changed=correct=total=0
    for key,row in rows.items():
        scores={int(k):float(v) for k,v in (row.get("hyper_scores") or {}).items()}
        candidates = {int(x) for x in (row.get("candidate_labels") or [])}
        if row.get("hyper_margin",0.0)<=margin_limit:
            for label,value in row.get("related_consensus",{}).items():
                # Candidate-constrained reranking: structural evidence may
                # reorder MLLM candidates, but cannot introduce a new label.
                if not candidates or int(label) in candidates:
                    scores[label]=scores.get(label,0.0)+gamma*value
        pred=max(scores.items(),key=lambda kv:(kv[1],-kv[0]))[0] if scores else None
        changed+=int(pred!=row.get("hyper_pred"))
        for gt in row.get("gt",[]):
            total+=1; correct+=int(pred==gt); before=row.get("hyper_pred")==gt; after=pred==gt
            fixed+=int((not before) and after); broken+=int(before and (not after))
        out[key]={**row,"related_pred":pred}
    return out,{"accuracy":100*correct/total if total else 0.0,"total":total,"fix_edges":fixed,"break_edges":broken,"net_edges":fixed-broken,"changed_pairs":changed,"precision":fixed/(fixed+broken) if fixed+broken else 0.0}

def main():
    traced=_setup()
    catalog=[]
    val_by_limit={}; test_by_limit={}
    for retrieval_limit in (2,4,8):
        val_by_limit[retrieval_limit]=_consensus(traced["val"], retrieval_limit)
        test_by_limit[retrieval_limit]=_consensus(traced["test"], retrieval_limit)
        for gamma in (0.02,0.05,0.10,0.20):
            for margin in (0.10,0.20):
                _,m=_apply(val_by_limit[retrieval_limit],gamma,margin)
                catalog.append({"retrieval_limit":retrieval_limit,"gamma":gamma,"margin":margin,**m})
    selected=max(catalog,key=lambda x:(x["accuracy"],x["precision"],-x["retrieval_limit"],-x["gamma"]))
    _,tm=_apply(test_by_limit[selected["retrieval_limit"]],selected["gamma"],selected["margin"])
    eligible = wrong = wrong_with_evidence = 0
    for row in test_by_limit[selected["retrieval_limit"]].values():
        for gt in row.get("gt", []):
            is_wrong = row.get("hyper_pred") != gt
            wrong += int(is_wrong)
            eligible += int(bool(row.get("related_count", 0)))
            wrong_with_evidence += int(is_wrong and bool(row.get("related_count", 0)))
    raw_total = raw_correct = 0
    for row in traced["test"].values():
        for gt in row.get("gt", []):
            raw_total += 1
            raw_correct += int(row.get("hyper_pred") == gt)
    base = {"accuracy": 100 * raw_correct / raw_total if raw_total else 0.0,
            "total": raw_total, "correct": raw_correct}
    tm["wrong_edge_coverage"] = wrong_with_evidence / wrong if wrong else 0.0
    tm["evidence_eligible_rate"] = eligible / tm["total"] if tm["total"] else 0.0
    summary={"protocol":"GoH related-pair retrieval; retrieval limit, gamma and margin selected on validation; test frozen","retrieval_limits":[2,4,8],"catalog":catalog,"selected":selected,"test_base":base,"test":tm,"delta_pt":tm["accuracy"]-base["accuracy"],"excluded_sources":["triangle","path rules","conflict","text"]}
    out=settings.ensure_outputs("phase10"); (out/"related_pair_consensus_results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"related_pair_consensus_report.md").write_text(
        f"# Related-pair consensus\n\n"
        f"GoH baseline: {base['accuracy']:.2f}%\n\n"
        f"Consensus: {tm['accuracy']:.2f}% ({summary['delta_pt']:+.2f}pt)\n\n"
        f"Fix/break: {tm['fix_edges']}/{tm['break_edges']}; precision: {100*tm['precision']:.1f}%.\n\n"
        f"Wrong-edge coverage: {100*tm['wrong_edge_coverage']:.1f}%; eligible-edge rate: {100*tm['evidence_eligible_rate']:.1f}%.\n\n"
        f"Protocol: top-{selected['retrieval_limit']} related pairs sharing one endpoint; retrieval limit, gamma and margin selected on validation only.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary,ensure_ascii=False,indent=2)); return summary
if __name__=="__main__": main()
