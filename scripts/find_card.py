"""Search the local catalog by name. Answers "is this card even in there?"

    python scripts/find_card.py sprigatito
    python scripts/find_card.py "charizard ex"
    python scripts/find_card.py pikachu --set "Vivid Voltage"

Also reports whether each card has reference art downloaded and is present in
the gallery, because a card can be in the catalog but unrecognisable if its
image never made it to disk.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                    # noqa: E402
from cardreader.catalog import fetch, images     # noqa: E402
from cardreader.market import pricing            # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="+", help="part of the card name")
    parser.add_argument("--set", dest="set_name", default=None)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    needle = " ".join(args.query).lower()
    cards = fetch.load_catalog()

    hits = [c for c in cards if needle in (c.get("name") or "").lower()]
    if args.set_name:
        hits = [c for c in hits
                if args.set_name.lower() in (c.get("set_name") or "").lower()]

    if not hits:
        print(f'No card matching "{needle}" in {len(cards):,} cards.')
        # Offer near-misses so a typo is obvious.
        head = needle[:4]
        near = sorted({c["name"] for c in cards
                       if head and (c.get("name") or "").lower().startswith(head)})
        if near:
            print("\nDid you mean:")
            for name in near[:12]:
                print(f"  {name}")
        return 1

    hits.sort(key=lambda c: (c.get("released") or "", c.get("set_name") or ""))
    print(f'{len(hits)} card(s) matching "{needle}" '
          f'(catalog has {len(cards):,})\n')

    missing_art = 0
    for card in hits[:args.limit]:
        art = images.image_path(card, "small")
        has_art = art.exists()
        if not has_art:
            missing_art += 1
        flag = "" if has_art else "   [NO ART - cannot be recognised]"
        price = pricing.raw_price(card)
        price_s = f"{price.symbol}{price.amount:,.2f}" if price else "-"
        print(f"  {card['name'][:26]:<26} {card.get('set_name', '')[:22]:<22} "
              f"#{str(card.get('number', '')):<6} {(card.get('rarity') or '')[:18]:<18} "
              f"{price_s:>10}{flag}")

    if len(hits) > args.limit:
        print(f"  ... and {len(hits) - args.limit} more")

    print(f"\n{len(hits) - missing_art}/{len(hits)} have reference art on disk "
          f"(recognisable); {missing_art} missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
