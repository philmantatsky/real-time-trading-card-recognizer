"""Exercise the pricing module against the real catalog.

    python tests/test_pricing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader.catalog import fetch      # noqa: E402
from cardreader.market import pricing     # noqa: E402


def test_synthetic() -> bool:
    """Variant priority and source fallback, on hand-built records."""
    ok = True

    holo_wins = pricing.raw_price({
        "tcgplayer": {"updatedAt": "2026/08/01", "prices": {
            "normal": {"market": 1.50},
            "holofoil": {"market": 42.00},
        }}
    })
    if holo_wins is None or holo_wins.amount != 42.00:
        print(f"  [FAIL] variant priority: got {holo_wins}")
        ok = False
    else:
        print(f"  [ok]   variant priority: picked {holo_wins.variant} "
              f"${holo_wins.amount:.2f} over Normal $1.50")

    # 'market' missing -> fall back to 'mid', not to nothing.
    mid = pricing.raw_price({
        "tcgplayer": {"updatedAt": "2026/08/01",
                      "prices": {"holofoil": {"mid": 9.99, "low": 5.00}}}
    })
    if mid is None or mid.amount != 9.99:
        print(f"  [FAIL] market->mid fallback: got {mid}")
        ok = False
    else:
        print(f"  [ok]   market->mid fallback: ${mid.amount:.2f}")

    # No TCGplayer data at all -> Cardmarket in EUR.
    eur = pricing.raw_price({
        "tcgplayer": {"prices": {}},
        "cardmarket": {"updatedAt": "2026/08/01", "prices": {"trendPrice": 7.25}},
    })
    if eur is None or eur.currency != "EUR" or eur.symbol != "€":
        print(f"  [FAIL] cardmarket fallback: got {eur}")
        ok = False
    else:
        print(f"  [ok]   cardmarket fallback: {eur.symbol}{eur.amount:.2f}")

    # No data anywhere must be None, never a zero price.
    if pricing.raw_price({"name": "x"}) is not None:
        print("  [FAIL] missing data should yield None")
        ok = False
    else:
        print("  [ok]   missing data -> None (not $0.00)")

    return ok


def test_real_catalog() -> bool:
    try:
        cards = fetch.load_catalog()
    except FileNotFoundError:
        print("  [skip] no catalog yet - run scripts/build_catalog.py")
        return True

    priced = 0
    stale_days = []
    for card in cards:
        price = pricing.raw_price(card)
        if price:
            priced += 1
            age = price.age_days()
            if age is not None:
                stale_days.append(age)

    pct = 100.0 * priced / len(cards)
    print(f"  [ok]   coverage: {priced}/{len(cards)} cards priced ({pct:.1f}%)")

    if stale_days:
        stale_days.sort()
        median = stale_days[len(stale_days) // 2]
        print(f"  [ok]   snapshot age: median {median}d, "
              f"range {stale_days[0]}-{stale_days[-1]}d")

    # Show a few real cards so the formatting is eyeballable.
    print("\n  samples:")
    shown = 0
    for card in cards:
        price = pricing.raw_price(card)
        if price and price.amount > 50:
            print(f"    {card['name'][:22]:<22s} {card['set_name'][:18]:<18s} "
                  f"{pricing.summary(card)}")
            shown += 1
            if shown >= 6:
                break

    return pct > 50.0


def main() -> int:
    print("Pricing tests\n")
    print(" synthetic:")
    a = test_synthetic()
    print("\n real catalog:")
    b = test_real_catalog()
    print(f"\n{'PASS' if a and b else 'FAIL'}")
    return 0 if (a and b) else 1


if __name__ == "__main__":
    raise SystemExit(main())
