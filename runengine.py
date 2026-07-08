#!/usr/bin/env python3
"""
Shared run-engine for the wiki DPR disk-rescore benchmark. All queries
drive searches through this module so the two rescore patterns, both load models, and
recall@100 are defined in exactly one place.

Patterns (Section 6 of the request):
  A  single-stage: quantized index pre-selects, engine rescores against originals in one
     call (params.quantization.rescore + oversampling). Elastic's pattern, run our way.
  B  two-stage: Query-API prefetch pulls an oversampled set from the in-RAM quantized
     vectors (rescore off), then the outer query rescores that bounded set against the
     on-disk originals. Qdrant's documented large-scale-search pattern.

Load models (Section 9):
  closed-loop: fixed client concurrency, back-to-back queries. Matches Elastic's harness;
     reports latency (avg/p95/p99) and QPS together.
  open-loop:   Poisson arrivals at a target rate, dispatched regardless of completion.
     Reports achieved QPS and tail latency under load; sweep the rate to find saturation.

Latency is client-side end-to-end, so run this ON the benchmark node next to the cluster.
"""
from __future__ import annotations

import time
import json
import random
import statistics
import threading
import urllib.request
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

from qdrant_client import models

LIMIT = 100  # recall@100 per the request


@dataclass
class SearchConfig:
    pattern: str               # "A" or "B"
    ef: int
    rescore: bool
    oversampling: float | None  # rescore oversampling factor; 1.0 for blog runs


def build_query_kwargs(collection, vec, cfg: SearchConfig):
    """Map a SearchConfig to query_points kwargs for pattern A or B."""
    if cfg.pattern == "A":
        qsp = dict(ignore=False, rescore=cfg.rescore)
        if cfg.oversampling is not None:
            qsp["oversampling"] = cfg.oversampling
        return dict(
            collection_name=collection, query=vec, limit=LIMIT,
            search_params=models.SearchParams(
                hnsw_ef=cfg.ef,
                quantization=models.QuantizationSearchParams(**qsp)),
            with_payload=False, with_vectors=False)
    if cfg.pattern == "B":
        pref_limit = int(round((cfg.oversampling or 1.0) * LIMIT))
        # ef must cover the prefetch limit, else HNSW explores only `ef` candidates
        # while we asked for pref_limit and the tail of the set is under-explored.
        pref_ef = max(cfg.ef, pref_limit)
        return dict(
            collection_name=collection,
            prefetch=models.Prefetch(
                query=vec, limit=pref_limit,
                params=models.SearchParams(
                    hnsw_ef=pref_ef,
                    quantization=models.QuantizationSearchParams(ignore=False, rescore=False))),
            query=vec, limit=LIMIT,
            search_params=models.SearchParams(
                quantization=models.QuantizationSearchParams(ignore=False, rescore=cfg.rescore)),
            with_payload=False, with_vectors=False)
    raise ValueError(f"unknown pattern {cfg.pattern!r}")


def pct(vals, p):
    s = sorted(vals)
    if not s:
        return float("nan")
    i = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[i], 2)


def measure_recall(client, collection, queries, cfg: SearchConfig):
    """recall@100 over the full fixed query set against the published ground truth."""
    hit, tot = 0.0, 0
    for q in queries:
        res = client.query_points(**build_query_kwargs(collection, q["vector"], cfg)).points
        ann = {p.id for p in res[:LIMIT]}
        gt = q["gt"]
        hit += len(ann & gt) / float(len(gt))
        tot += 1
    return round(hit / tot, 4)


def closed_loop(client, collection, queries, cfg: SearchConfig, concurrency, duration):
    """Fixed-concurrency back-to-back load. Reports QPS + latency together."""
    n = len(queries)
    deadline = time.time() + duration
    lat = [[] for _ in range(concurrency)]
    cnt = [0] * concurrency

    def worker(w):
        i = w
        while time.time() < deadline:
            t0 = time.time()
            client.query_points(**build_query_kwargs(collection, queries[i % n]["vector"], cfg))
            lat[w].append((time.time() - t0) * 1000.0)
            cnt[w] += 1
            i += 1

    ths = [threading.Thread(target=worker, args=(w,)) for w in range(concurrency)]
    t0 = time.time()
    for t in ths: t.start()
    for t in ths: t.join()
    el = time.time() - t0
    alll = [x for sub in lat for x in sub]
    return {"model": "closed", "concurrency": concurrency,
            "qps": round(sum(cnt) / el, 1), "count": sum(cnt),
            "avg_ms": round(statistics.mean(alll), 2) if alll else None,
            "p95_ms": pct(alll, 95), "p99_ms": pct(alll, 99)}


def open_loop(client, collection, queries, cfg: SearchConfig, target_qps, duration,
              max_workers=512, seed=0):
    """Poisson arrivals at target_qps, dispatched regardless of completion."""
    n = len(queries)
    lat, lock = [], threading.Lock()
    done = [0]

    def task(vec):
        t0 = time.time()
        client.query_points(**build_query_kwargs(collection, vec, cfg))
        dt = (time.time() - t0) * 1000.0
        with lock:
            lat.append(dt); done[0] += 1

    rng = random.Random(seed)
    submitted = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        start = time.time()
        deadline = start + duration
        next_t = start
        while time.time() < deadline:
            now = time.time()
            if now >= next_t:
                ex.submit(task, queries[submitted % n]["vector"])
                submitted += 1
                next_t += rng.expovariate(target_qps)
            else:
                time.sleep(min(0.002, next_t - now))
        el = time.time() - start
        with lock:
            completed = done[0]      # snapshot before the pool drains queued tasks
            lat_snap = list(lat)     # latencies observed within the window
    return {"model": "open", "target_qps": target_qps, "submitted": submitted,
            "completed": completed, "achieved_qps": round(completed / el, 1),
            "avg_ms": round(statistics.mean(lat_snap), 2) if lat_snap else None,
            "p95_ms": pct(lat_snap, 95), "p99_ms": pct(lat_snap, 99)}


def scrape_metrics(base_url, api_key):
    """Best-effort pull of Qdrant's Prometheus /metrics (Qdrant-side gauges only;
    resident RAM / page cache / disk IOPS come from the node-side sampler)."""
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/metrics",
                                     headers={"api-key": api_key or ""})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:
        return f"__error__ {e}"