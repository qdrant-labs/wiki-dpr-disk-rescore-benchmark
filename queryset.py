#!/usr/bin/env python3
"""
Fixed benchmark query set loader for the wiki DPR disk-rescore benchmark.

Reads queries.parquet (10k queries, 768d e5-base-v2, with a precomputed top-100
ground truth in `closest_ids`). The published GT is used verbatim so recall@100 is
reproducible and matches what we publish in the reproduction kit. Self id is left in
GT exactly as published; the ANN search also returns self, so it is a shared neighbor
on both sides and does not bias the metric.
"""

import pyarrow.parquet as pq

EXPECTED_DIM = 768


def load_queries(path="queries.parquet", limit=None):
    """-> list of {'id': int, 'vector': list[float], 'gt': set[int], 'text': str}."""
    pf = pq.ParquetFile(path)
    out = []
    for batch in pf.iter_batches(batch_size=2000,
                                 columns=["id", "query", "embedding", "closest_ids"]):
        d = batch.to_pydict()
        for i in range(len(d["id"])):
            vec = d["embedding"][i]
            if len(vec) != EXPECTED_DIM:
                raise ValueError(f"query {d['id'][i]} is {len(vec)}d, expected {EXPECTED_DIM}d "
                                 f"- query set does not match the collection")
            out.append({
                "id": int(d["id"][i]),
                "vector": vec,
                "gt": {int(x) for x in d["closest_ids"][i]},
                "text": d["query"][i],
            })
            if limit and len(out) >= limit:
                return out
    return out


def recall_at_k(returned_ids, gt, k=100):
    ann = set(returned_ids[:k])
    return len(ann & gt) / float(len(gt)) if gt else float("nan")


if __name__ == "__main__":
    import sys
    qs = load_queries(sys.argv[1] if len(sys.argv) > 1 else "queries.parquet")
    dims = {len(q["vector"]) for q in qs}
    gtlens = {len(q["gt"]) for q in qs}
    self_in_gt = sum(1 for q in qs if q["id"] in q["gt"])
    print(f"queries={len(qs)} dims={dims} gt_sizes={sorted(gtlens)} "
          f"self_in_gt={self_in_gt}/{len(qs)}")