# Legal notes

Not legal advice. These are the third-party rights this project touches, written
down so anyone using or forking it knows what they are dealing with.

## Card artwork

Pokémon card images and card designs are copyright **Nintendo / Creatures Inc. /
GAME FREAK inc.** This project is unaffiliated with and unendorsed by them.

No artwork is distributed in this repository. `scripts/build_catalog.py`
downloads it to your machine at build time, and `.gitignore` keeps `data/` out
of git. **Do not commit card images**, and think carefully before distributing
any build artifact derived from them.

## Card data and pricing

Card metadata and the TCGplayer / Cardmarket price snapshots come from
[pokemontcg.io](https://pokemontcg.io/) and are subject to their API terms. Get
your own free key at <https://dev.pokemontcg.io/> rather than sharing one.

Prices are **snapshots with an `updatedAt` date**, not live quotes. The app
displays that age deliberately; do not present them as current market prices.

## Pretrained model weights

The embedding model is fine-tuned from NVIDIA's `retail_object_recognition`
checkpoint, obtained from NGC and governed by its own license, plus the TAO
Toolkit EULA accepted when pulling the container.

**Trained weights are therefore not distributed here.** Run
`scripts/train_arcface.py` to produce your own. If you intend to redistribute
weights derived from the NGC checkpoint, read that license first.

## Gallery embeddings

The gallery is a set of numeric vectors derived from the card artwork. Vectors
are not images, which puts them on considerably safer ground than shipping the
art itself — but they are still derived from copyrighted work, and they are
regenerable in about five minutes with `scripts/build_gallery_trt.py`. They are
not committed.

## TensorRT engines

Compiled against a specific GPU architecture and TensorRT version. They would
not load on another machine even if distributed, so they are not committed.

## Scope of the MIT license

`LICENSE` covers **the source code in this repository only**. It grants no
rights to any of the above.
