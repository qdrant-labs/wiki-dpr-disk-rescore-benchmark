#!/usr/bin/env python3
"""
Stream kenhktsui/wiki_dpr_e5 (21,015,300 rows, e5-base-v2, 768d) into a Qdrant cluster.

Throughput design (v2):
  - A background thread PREFETCHES each shard file to local disk (hf_hub_download)
    one or two ahead, so a single big sequential download overlaps with upload,
    instead of many small HTTPS range reads in the hot path.
  - Points are sent as models.Batch (ids / vectors / payloads lists). No per-point
    PointStruct => no pydantic validation over 21M x 768d vectors. This is the big
    win; PointStruct construction was the main cost, not the network.
  - Uploads run on a THREAD pool of client.upsert(wait=False). qdrant-client's
    parallel= (multiprocessing) segfaults on macOS / py3.14 and the work is
    network-bound anyway.
  - indexing_threshold=0 during load, flipped to a real value at the end so HNSW
    builds once. Vectors on_disk + int8 scalar quant (always_ram).
  - Per-shard checkpoints (.ckpt_wiki_dpr_e5/<file>.done) => Ctrl-C and rerun
    resumes. Local shard cache is deleted as each shard finishes; ~2 shards on
    disk at a time. point id == dataset id (unique 1..21015300), idempotent.

Run:
    pip install qdrant-client huggingface_hub pyarrow
    export QDRANT_URL="http://localhost:6333"
    export QDRANT_API_KEY="..."
    SMOKE_TEST=1 python3 scripts/load_data.py
    python3 scripts/load_data.py              # full 21M

Faster still on a fat pipe: PREFER_GRPC=1 (gRPC upsert has lower per-call overhead).
Query side: passages encoded as "passage: ...". Embed queries as "query: <text>"
with intfloat/e5-base-v2, COSINE.
"""

import os
import sys
import json
import time
import queue
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from qdrant_client import QdrantClient, models

# ----------------------------- config -----------------------------
REPO            = os.getenv("HF_REPO", "kenhktsui/wiki_dpr_e5")
COLLECTION      = os.getenv("COLLECTION", "wiki_dpr_e5")
VECTOR_DIM      = 768
DISTANCE        = models.Distance.COSINE

QDRANT_URL      = os.environ["QDRANT_URL"]
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
PREFER_GRPC     = os.getenv("PREFER_GRPC", "0") == "1"

CHUNK           = int(os.getenv("CHUNK", "512"))     # points per upsert
PARALLEL        = int(os.getenv("PARALLEL", "16"))   # upload threads
PREFETCH        = int(os.getenv("PREFETCH", "2"))    # shards held on disk ahead
MAX_INFLIGHT    = PARALLEL * 4                        # upsert backpressure cap

QUANTIZE        = os.getenv("QUANTIZE", "1") == "1"
ON_DISK_VEC     = os.getenv("ON_DISK", "1") == "1"
ON_DISK_PAYLOAD = os.getenv("ON_DISK_PAYLOAD", "1") == "1"
SMOKE_TEST      = os.getenv("SMOKE_TEST", "0") == "1"

INDEXING_THRESHOLD_FINAL = int(os.getenv("INDEXING_THRESHOLD", "20000"))
HNSW_M          = int(os.getenv("HNSW_M", "16"))
HNSW_EF_CONSTRUCT = int(os.getenv("HNSW_EF_CONSTRUCT", "256"))
CKPT_DIR        = Path(os.getenv("CKPT_DIR", ".ckpt_wiki_dpr_e5"))
CACHE_DIR       = Path(os.getenv("SHARD_CACHE", ".shard_cache"))
# ------------------------------------------------------------------

CKPT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
_tls = threading.local()


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY,
                        prefer_grpc=PREFER_GRPC, timeout=120)


def _worker_client() -> QdrantClient:
    c = getattr(_tls, "client", None)
    if c is None:
        c = get_client()
        _tls.client = c
    return c


def done(name: str) -> bool:
    return (CKPT_DIR / (name + ".done")).exists()


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION):
        client.update_collection(
            collection_name=COLLECTION,
            hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )
        print(f"[collection] '{COLLECTION}' exists, indexing paused for bulk load; "
              f"hnsw_m={HNSW_M} ef_construct={HNSW_EF_CONSTRUCT} requested")
        return
    quant = (
        models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, always_ram=True
            )
        ) if QUANTIZE else None
    )
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=VECTOR_DIM, distance=DISTANCE, on_disk=ON_DISK_VEC
        ),
        quantization_config=quant,
        on_disk_payload=ON_DISK_PAYLOAD,
        hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )
    print(f"[collection] created '{COLLECTION}'  dim={VECTOR_DIM} {DISTANCE.value} "
          f"on_disk={ON_DISK_VEC} quant={'int8' if QUANTIZE else 'none'} "
          f"on_disk_payload={ON_DISK_PAYLOAD} hnsw_m={HNSW_M} "
          f"ef_construct={HNSW_EF_CONSTRUCT}")


def list_shards(fs: HfFileSystem) -> list[str]:
    files = sorted(fs.glob(f"datasets/{REPO}/**/*.parquet"))
    if not files:
        files = sorted(fs.glob(f"datasets/{REPO}@refs/convert/parquet/**/*.parquet"))
    if not files:
        sys.exit(f"No parquet files found for {REPO}")
    return files[:1] if SMOKE_TEST else files


def prefetch_worker(shards: list[str], q: "queue.Queue") -> None:
    for path in shards:
        name = Path(path).name
        if done(name):
            continue
        fn = path.split(f"datasets/{REPO}/", 1)[1]   # repo-relative filename
        # set HF_HUB_DOWNLOAD_TIMEOUT (e.g. 30) so a stalled transfer RAISES instead
        # of hanging forever; resume_download continues a partial file on retry.
        local = None
        for attempt in range(6):
            try:
                local = hf_hub_download(repo_id=REPO, filename=fn, repo_type="dataset",
                                        local_dir=str(CACHE_DIR))
                break
            except Exception as e:
                wait = min(60, 2 ** attempt)
                print(f"[prefetch] {name} attempt {attempt+1} failed ({e}); retry in {wait}s")
                time.sleep(wait)
        if local is None:
            q.put(("__error__", f"{name}: download failed after retries"))
            break
        q.put((path, local))
    q.put(None)


def shard_chunks(local_path: str):
    pf = pq.ParquetFile(local_path)
    cols = ["id", "text", "title", "embedding"]
    for b in pf.iter_batches(batch_size=CHUNK, columns=cols):
        d = b.to_pydict()
        payloads = [{"text": t, "title": ti}
                    for t, ti in zip(d["text"], d["title"])]
        yield [int(x) for x in d["id"]], d["embedding"], payloads


def upsert_chunk(args) -> int:
    ids, vecs, payloads = args
    c = _worker_client()
    for attempt in range(5):
        try:
            c.upsert(collection_name=COLLECTION,
                     points=models.Batch(ids=ids, vectors=vecs, payloads=payloads),
                     wait=False)
            return len(ids)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    return 0


def upload_local_shard(local_path: str, pool: ThreadPoolExecutor) -> int:
    inflight, total = [], 0
    for chunk in shard_chunks(local_path):
        inflight.append(pool.submit(upsert_chunk, chunk))
        if len(inflight) >= MAX_INFLIGHT:
            for f in inflight:
                total += f.result()
            inflight = []
    for f in inflight:
        total += f.result()
    return total


def main() -> None:
    fs = HfFileSystem()
    client = get_client()
    ensure_collection(client)

    shards = list_shards(fs)
    total_shards = len(shards)
    already = sum(1 for p in shards if done(Path(p).name))
    print(f"[shards] {total_shards} files, {already} already done  "
          f"(threads={PARALLEL} chunk={CHUNK} prefetch={PREFETCH} grpc={PREFER_GRPC})")

    q: "queue.Queue" = queue.Queue(maxsize=PREFETCH)
    threading.Thread(target=prefetch_worker, args=(shards, q), daemon=True).start()

    started, n = time.time(), already
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        while True:
            item = q.get()
            if item is None:
                break
            if item[0] == "__error__":
                sys.exit(f"[prefetch] download failed: {item[1]}")
            path, local = item
            name = Path(path).name
            n += 1
            t0 = time.time()
            cnt = upload_local_shard(local, pool)
            (CKPT_DIR / (name + ".done")).write_text(
                json.dumps({"ts": time.time(), "points": cnt}))
            try:
                os.remove(local)            # free disk as we go
            except OSError:
                pass
            rate = cnt / max(time.time() - t0, 1e-6)
            print(f"[{n}/{total_shards}] {name}  {cnt} pts  "
                  f"({time.time()-t0:.0f}s, {rate:.0f} pts/s)")

    print(f"[upload] done in {(time.time()-started)/60:.1f} min")

    print(f"[index] indexing_threshold={INDEXING_THRESHOLD_FINAL}, building HNSW...")
    client.update_collection(
        collection_name=COLLECTION,
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=INDEXING_THRESHOLD_FINAL),
    )
    while True:
        info = client.get_collection(COLLECTION)
        print(f"[index] status={info.status} points={info.points_count} "
              f"indexed={info.indexed_vectors_count}")
        if info.status == models.CollectionStatus.GREEN:
            break
        time.sleep(15)
    print("[done] collection is GREEN and searchable.")


if __name__ == "__main__":
    main()