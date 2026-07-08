# wiki-dpr-disk-rescore-benchmark

Harness and published results for the wiki DPR / e5 disk-rescore benchmark described
in the Qdrant blog post on Elasticsearch DiskBBQ.

At recall@100 ≈ 0.96, TurboQuant 4-bit with two-stage bounded rescore and
`async_scorer=true` outperforms Elasticsearch's published DiskBBQ numbers:

| Configuration | Nodes | Recall@100 | QPS | Avg latency | P99 |
|---------------|-------|----------:|----:|------------:|----:|
| Elasticsearch DiskBBQ (published) | 3 × 7 vCPU / 26 GB, RF=2 | 0.9599 | 32.4 | 122.6 ms | 184.3 ms |
| Qdrant two-stage Pattern B | 3 × 2 vCPU / 8 GB, RF=1 | 0.9596 | **67.2** | **59.5 ms** | 86.0 ms |
| Qdrant two-stage Pattern B | 3 × 4 vCPU / 16 GB, RF=1 | 0.9596 | **111.9** | **35.7 ms** | 83.1 ms |

Elastic reference values are from Elastic Search Labs (June 2026). Qdrant rows are
from `results/published/` on the same dataset and load model.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export QDRANT_URL=https://your-host:6333
export QDRANT_API_KEY=your-key

# queries.parquet at repo root — see docs/REPRODUCE.md
python3 queryset.py queries.parquet
python3 dryrun.py
scripts/run_profile.sh qdrant_2vcpu8gb   # or qdrant_4vcpu16gb
```

## What's in the repo

| Path | Purpose |
|------|---------|
| `benchmark.py`, `runengine.py`, `queryset.py` | Benchmark harness (Pattern A + B, ef sweep) |
| `dryrun.py` | Sanity check on 20 queries before a full run |
| `scripts/load_data.py` | Load `kenhktsui/wiki_dpr_e5` (21M × 768d) |
| `scripts/run_profile.sh` | Run a named profile from `configs/runs/` |
| `configs/qdrant_config.yaml` | Self-hosted `async_scorer` toggle |
| `configs/node_specs.json` | Node sizing reference |
| `configs/runs/qdrant_2vcpu8gb.env` | Small-node profile (blog headline row) |
| `configs/runs/qdrant_4vcpu16gb.env` | Large-node profile |
| `results/published/qdrant_2vcpu8gb.csv` | Published results — 3 × 2 vCPU / 8 GB |
| `results/published/qdrant_4vcpu16gb.csv` | Published results — 3 × 4 vCPU / 16 GB |
| `docs/REPRODUCE.md` | Full reproduction steps |

## Rescore patterns

- **Pattern A** — single-stage rescore (Elastic's Qdrant query shape in their benchmark)
- **Pattern B** — two-stage prefetch + bounded rescore (Qdrant documented approach)

Both patterns are swept in every run. Blog headline numbers use Pattern B at
`hnsw_ef=50`, oversampling=1.

## Not included

- `queries.parquet` (~56 MB) — gitignored; see `docs/REPRODUCE.md`
- API keys or cluster URLs

## License

Benchmark code: use and adapt with attribution. Dataset `kenhktsui/wiki_dpr_e5`
is subject to its Hugging Face license.
