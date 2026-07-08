# Reproduction Guide

Reproduce the blog benchmark on your own Qdrant cluster.

## Prerequisites

- Python 3.10+
- Qdrant **1.18.2+** with **21,015,300** points from [`kenhktsui/wiki_dpr_e5`](https://huggingface.co/datasets/kenhktsui/wiki_dpr_e5)
- `queries.parquet` at the repository root (~56 MB, not committed)
- Linux host with io_uring support for `async_scorer` (recommended)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export QDRANT_URL=https://your-host:6333
export QDRANT_API_KEY=your-api-key
```

## Query set

`queries.parquet` columns:

| Column | Description |
|--------|-------------|
| `id` | Query id |
| `query` | Raw query text |
| `embedding` | 768-d e5-base-v2 vector |
| `closest_ids` | Ground-truth top-100 ids for recall@100 |

```bash
python3 queryset.py queries.parquet
# Expected: queries=10000 dims={768} gt_sizes=[100]
```

Obtain the same 10k-query file used for the published runs, or regenerate ground
truth with exhaustive search (recall values will differ if GT differs).

## 1. Load the collection

```bash
export COLLECTION=wiki_dpr_e5
export ON_DISK=1
export QUANTIZE=1
export HNSW_M=16
export HNSW_EF_CONSTRUCT=256
python3 scripts/load_data.py
```

Smoke test first: `SMOKE_TEST=1 python3 scripts/load_data.py`

Required collection state for the benchmark:

- 21,015,300 points, 768d, cosine
- `vectors.on_disk=true`
- HNSW `m=16`, `ef_construct=256`
- TurboQuant 4-bit applied by the harness before the sweep (or pre-configured)

## 2. Enable async_scorer

Edit `configs/qdrant_config.yaml`:

```yaml
storage:
  performance:
    async_scorer: true
```

Restart Qdrant, then:

```bash
export ASYNC_SCORER=true
```

## 3. Dry run

```bash
python3 dryrun.py
```

Validates Pattern A (single-stage) and Pattern B (two-stage) query shapes on 20
queries before the full ef sweep.

## 4. Run the benchmark

Two profiles match the blog's cluster sizes:

| Profile | Cluster |
|---------|---------|
| `qdrant_2vcpu8gb` | 3 × 2 vCPU / 8 GB per node |
| `qdrant_4vcpu16gb` | 3 × 4 vCPU / 16 GB per node |

```bash
scripts/run_profile.sh qdrant_2vcpu8gb
# or
scripts/run_profile.sh qdrant_4vcpu16gb
```

Each profile sweeps `hnsw_ef` ∈ {50, 100, 150, 200, 256} with oversampling=1,
running both Pattern A and Pattern B at each point. Load model:

- **Closed-loop:** concurrency 4, 120 s per point (primary comparison metric)
- **Open-loop:** 32 QPS target, 120 s (saturation check)

Output is written to `results/qdrant_2vcpu8gb/` or `results/qdrant_4vcpu16gb/`.

Run the harness from a client machine with low network latency to the cluster,
matching Elastic's client-and-server separation.

## Customization

### Replication factor

Published runs used **RF=1**. To match a different replication factor, set it when
the collection is first created — before loading data. In `scripts/load_data.py`,
add `replication_factor=N` to the `client.create_collection(...)` call:

```python
client.create_collection(
    collection_name=COLLECTION,
    replication_factor=2,  # requires a cluster with ≥ N nodes
    ...
)
```

You must recreate the collection (or use a new collection name) if it already
exists with a different factor.

### Quantization

The harness sets **TurboQuant 4-bit** at the start of each run in `benchmark.py`
(`set_turboquant()`). To use a different encoding, edit the config dict:

```python
config = {"turbo": {"always_ram": True, "bits": "bits4"}}
```

Change `"bits4"` to the TurboQuant width your Qdrant version supports, then rerun
from a clean collection state. Wait for the collection to return to `green` after
the quantization rebuild before benchmarking.

Load-time quantization in `scripts/load_data.py` (scalar int8 during ingest) is
replaced by this step; leave `QUANTIZE=1` as-is unless you are modifying the
loader for a custom ingest path.
