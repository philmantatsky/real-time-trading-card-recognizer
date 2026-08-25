"""Read market value out of the catalog's embedded price snapshots.

pokemontcg.io ships TCGplayer (USD) and Cardmarket (EUR) price blobs inside each
card record, so raw pricing needs no extra API access or credentials.

The tradeoff is freshness: these are snapshots carrying their own ``updatedAt``,
not live quotes. That date is surfaced rather than hidden -- a confidently
displayed price that is three weeks stale is worse than one labelled as stale.

PSA graded value and population data are deliberately out of scope here; they
need a separate PSA API token.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional

# Preference order when a card has several printings priced. A holofoil and a
# normal printing of the same card can differ by an order of magnitude, so the
# variant actually shown matters.
VARIANT_PRIORITY = (
    "1stEditionHolofoil",
    "1stEditionNormal",
    "holofoil",
    "reverseHolofoil",
    "unlimitedHolofoil",
    "normal",
    "unlimited",
)

# Human-facing labels for the variant keys above.
VARIANT_LABELS = {
    "1stEditionHolofoil": "1st Ed Holo",
    "1stEditionNormal": "1st Ed",
    "holofoil": "Holo",
    "reverseHolofoil": "Reverse Holo",
    "unlimitedHolofoil": "Unlimited Holo",
    "normal": "Normal",
    "unlimited": "Unlimited",
}


@dataclass
class Price:
    amount: float
    currency: str          # "USD" or "EUR"
    variant: str           # human label, e.g. "Holo"
    source: str            # "TCGplayer" or "Cardmarket"
    updated: Optional[str]  # snapshot date as reported upstream
    url: Optional[str] = None

    @property
    def symbol(self) -> str:
        return "$" if self.currency == "USD" else "€"

    def age_days(self) -> Optional[int]:
        """How stale the snapshot is, or None if the date is unparseable."""
        if not self.updated:
            return None
        for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%Y/%m/%d %H:%M:%S"):
            try:
                stamp = datetime.strptime(self.updated, fmt).replace(tzinfo=timezone.utc)
                return (datetime.now(timezone.utc) - stamp).days
            except ValueError:
                continue
        return None

    def format(self) -> str:
        text = f"{self.symbol}{self.amount:,.2f} {self.variant}"
        age = self.age_days()
        if age is None:
            return text
        if age <= 1:
            return f"{text} (today)"
        return f"{text} ({age}d old)"


def _tcgplayer(card: Dict) -> Optional[Price]:
    blob = card.get("tcgplayer") or {}
    prices = blob.get("prices") or {}
    if not prices:
        return None

    # Honour the priority order first, then fall back to whatever exists so an
    # unusual variant key still yields a price rather than nothing.
    keys = [k for k in VARIANT_PRIORITY if k in prices]
    keys += [k for k in prices if k not in VARIANT_PRIORITY]

    for key in keys:
        entry = prices.get(key) or {}
        # 'market' is the actual transacted average; 'mid' is a listing midpoint
        # and only a fallback when nothing has sold recently.
        value = entry.get("market") or entry.get("mid") or entry.get("low")
        if value:
            return Price(
                amount=float(value),
                currency="USD",
                variant=VARIANT_LABELS.get(key, key),
                source="TCGplayer",
                updated=blob.get("updatedAt"),
                url=blob.get("url"),
            )
    return None


def _cardmarket(card: Dict) -> Optional[Price]:
    blob = card.get("cardmarket") or {}
    prices = blob.get("prices") or {}
    value = (prices.get("trendPrice") or prices.get("averageSellPrice")
             or prices.get("avg30"))
    if not value:
        return None
    return Price(
        amount=float(value),
        currency="EUR",
        variant="Trend",
        source="Cardmarket",
        updated=blob.get("updatedAt"),
        url=blob.get("url"),
    )


def raw_price(card: Dict) -> Optional[Price]:
    """Best available raw (ungraded) price, TCGplayer preferred."""
    return _tcgplayer(card) or _cardmarket(card)


def summary(card: Dict) -> str:
    """One-line price string for the overlay."""
    price = raw_price(card)
    if price is None:
        return "no price data"
    # "NM": TCGplayer's headline market price tracks near-mint sales;
    # the app cannot judge condition, so say which condition the number is.
    return f"{price.format()} NM - {price.source}"
