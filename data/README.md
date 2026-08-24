# data/

This directory is intentionally empty in the repository. **Nothing here is
committed** -- it holds third-party card artwork and large generated artifacts.

Populate it with the scripts in `scripts/`:

```bash
python scripts/build_catalog.py
```

That fetches card metadata and reference art from pokemontcg.io into:

```
data/catalog/cards.jsonl     ~21 MB   card metadata + price snapshots
data/catalog/by_set/         per-set checkpoints (the fetch is resumable)
data/images/small/           ~3.1 GB  reference card art
```

Then build the perceptual-hash fallback index:

```bash
python scripts/build_index.py
```

```
data/index/phash.npz         ~0.3 MB
```

`data/captures/` fills up when you press `s` in the live app.

## Why none of this is in git

* **Card artwork is copyrighted** by Nintendo / Creatures / GAME FREAK.
* **Card data** comes from pokemontcg.io under their API terms.
* It is **3+ GB**, and all of it is regenerable from the commands above.

Get a free API key at <https://dev.pokemontcg.io/> and set `POKEMONTCG_API_KEY`
before running the catalog build -- the anonymous tier is capped at 1000
requests/day and the full fetch takes far longer without one.
