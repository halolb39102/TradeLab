"""Market symbol parsing and asset-class routing."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


ETF_SYMBOLS = {
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "TLT",
    "GLD",
    "SLV",
    "EFA",
    "EEM",
    "XLF",
    "XLK",
    "XLV",
    "XLE",
    "XLY",
    "XLP",
    "XLU",
    "XLI",
    "XLB",
    "XLRE",
    "VNQ",
    "VTI",
    "VOO",
    "IVV",
    "IWF",
    "IWD",
    "IWB",
    "IJH",
    "IJR",
    "MDY",
    "IEF",
    "SHY",
    "LQD",
    "HYG",
    "AGG",
    "BND",
    "ARKK",
    "SMH",
    "SOXX",
    "IYR",
    "USO",
    "UNG",
    "DBA",
    "UUP",
    "VEA",
    "VWO",
}

YF_FUTURES = {
    "ES=F",
    "NQ=F",
    "YM=F",
    "RTY=F",
    "CL=F",
    "GC=F",
    "SI=F",
    "ZB=F",
    "ZN=F",
    "ZF=F",
    "ZT=F",
    "6E=F",
    "6B=F",
    "6J=F",
    "HG=F",
    "NG=F",
    "RB=F",
    "HO=F",
    "ZC=F",
    "ZS=F",
    "ZW=F",
    "KC=F",
    "SB=F",
    "CT=F",
    "CC=F",
}

FOREX_SYMBOLS = {
    "EURUSD=X",
    "GBPUSD=X",
    "USDJPY=X",
    "USDCHF=X",
    "AUDUSD=X",
    "USDCAD=X",
    "NZDUSD=X",
    "EURGBP=X",
    "EURJPY=X",
    "GBPJPY=X",
    "EURCHF=X",
    "AUDJPY=X",
    "EURAUD=X",
    "EURCAD=X",
    "GBPCHF=X",
    "CADJPY=X",
    "AUDNZD=X",
    "USDSGD=X",
    "USDMXN=X",
    "USDNOK=X",
}

DEFAULT_ASSET_BASKETS = MappingProxyType({
    "stock": (
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "TSLA",
        "JPM", "V", "MA", "UNH", "XOM", "JNJ", "PG", "HD", "COST",
        "AVGO", "LLY", "MRK", "ABBV", "PEP", "KO", "BAC", "WMT",
        "NFLX", "AMD", "ADBE", "CRM", "CSCO", "ORCL", "QCOM", "TXN",
        "AMAT", "INTU", "IBM", "GE", "CAT", "BA", "MCD", "NKE", "DIS",
        "PYPL", "SBUX", "T", "VZ", "CMCSA", "PFE", "TMO", "LIN",
    ),
    "etf": (
        "SPY", "QQQ", "IWM", "DIA", "TLT", "GLD", "SLV", "EFA", "EEM",
        "XLF", "XLK", "XLV", "XLE", "XLY", "XLP", "XLU", "XLI", "XLB",
        "XLRE", "VNQ", "VTI", "VOO", "IVV", "IWF", "IWD", "IWB", "IJH",
        "IJR", "MDY", "IEF", "SHY", "LQD", "HYG", "AGG", "BND", "ARKK",
        "SMH", "SOXX", "IYR", "USO", "UNG", "DBA", "UUP", "VEA", "VWO",
    ),
    "future": (
        "ES=F", "NQ=F", "YM=F", "RTY=F", "CL=F", "GC=F", "SI=F", "HG=F",
        "NG=F", "RB=F", "HO=F", "ZB=F", "ZN=F", "ZF=F", "ZT=F", "6E=F",
        "6B=F", "6J=F", "ZC=F", "ZS=F", "ZW=F", "KC=F", "SB=F", "CT=F",
        "CC=F",
    ),
    # Quote currency is per-symbol: the pinned exchange is Kraken, which lists
    # BTC/ETH/SOL/etc. against USDT but quotes UNI/AAVE/ETC/NEAR/FIL/TRX/XLM only
    # against USD. Using /USDT for those raised BadSymbol on every cycle, dropped
    # 7/20 assets, and tripped the full-basket gate -> FAILED TO CONVERGE. Each
    # pair below is verified present in kraken.load_markets().
    "crypto": (
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
        "ADA/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT",
        "LTC/USDT", "BCH/USDT", "UNI/USD", "AAVE/USD", "ETC/USD",
        "ATOM/USDT", "NEAR/USD", "FIL/USD", "TRX/USD", "XLM/USD",
    ),
    "forex": (
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X",
        "USDCAD=X", "NZDUSD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X",
        "EURCHF=X", "AUDJPY=X", "EURAUD=X", "EURCAD=X", "GBPCHF=X",
        "CADJPY=X", "AUDNZD=X", "USDSGD=X", "USDMXN=X", "USDNOK=X",
    ),
})

# A cheap cross-asset sampler for a source that names no market at all: ~3-4
# liquid instruments per class so a blind idea still gets an honest read across
# the whole market without paying for every canonical basket.
BLIND_BATCH = (
    "AAPL", "MSFT", "NVDA",                # stock
    "SPY", "QQQ", "GLD", "TLT",            # etf
    "ES=F", "CL=F", "GC=F",               # future
    "BTC/USDT", "ETH/USDT", "SOL/USDT",   # crypto
    "EURUSD=X", "USDJPY=X", "GBPUSD=X",   # forex
)

# Runtime infrastructure, not research output. MappingProxyType prevents code in
# this process from replacing a class basket; tuple values prevent in-place
# symbol edits. Callers receive list copies when they need a working sequence.

ASSET_CLASSES = frozenset(DEFAULT_ASSET_BASKETS)

# How specifically the source named its market. ``specific`` -> the source's own
# tickers, ``class`` -> the whole declared asset class, ``any`` -> asset-agnostic.
ASSET_SCOPES = frozenset({"specific", "class", "any"})
ASSET_SCOPE_ALIASES = {
    "ticker": "specific", "tickers": "specific", "symbol": "specific",
    "symbols": "specific", "named": "specific", "instrument": "specific",
    "type": "class", "general": "class", "sector": "class", "asset_class": "class",
    "blind": "any", "none": "any", "unspecified": "any", "agnostic": "any",
    "all": "any", "mixed": "any",
}

ASSET_CLASS_ALIASES = {
    "stocks": "stock",
    "equity": "stock",
    "equities": "stock",
    "etfs": "etf",
    "futures": "future",
    "cryptocurrency": "crypto",
    "cryptocurrencies": "crypto",
    "fx": "forex",
    "currency": "forex",
    "currencies": "forex",
}


@dataclass(frozen=True)
class MarketSymbol:
    raw: str
    symbol: str
    asset_class: str
    data_provider: str
    exchange: str | None = None


def _normalize_forex(symbol: str) -> str:
    """Coerce a forex pair (``EUR/USD``, ``eurusd``, ``EURUSD=X``) to yfinance form."""
    cleaned = symbol.strip().upper().replace("/", "").replace("-", "")
    if not cleaned.endswith("=X"):
        cleaned = f"{cleaned}=X"
    return cleaned


def classify_symbol(raw: str) -> MarketSymbol:
    text = raw.strip()
    if ":" in text:
        prefix, symbol = text.split(":", 1)
        prefix = prefix.lower()
        if prefix in {"crypto", "ccxt"}:
            return MarketSymbol(raw=text, symbol=symbol.upper(), asset_class="crypto", data_provider="ccxt", exchange="kraken")
        if prefix in {"stock", "equity"}:
            return MarketSymbol(raw=text, symbol=symbol.upper(), asset_class="stock", data_provider="yfinance")
        if prefix == "etf":
            return MarketSymbol(raw=text, symbol=symbol.upper(), asset_class="etf", data_provider="yfinance")
        if prefix in {"future", "futures"}:
            return MarketSymbol(raw=text, symbol=symbol.upper(), asset_class="future", data_provider="yfinance")
        if prefix in {"forex", "fx", "currency"}:
            return MarketSymbol(raw=text, symbol=_normalize_forex(symbol), asset_class="forex", data_provider="yfinance")

    upper = text.upper()
    if "/" in upper:
        return MarketSymbol(raw=text, symbol=upper, asset_class="crypto", data_provider="ccxt", exchange="kraken")
    if upper.endswith("-USD") and upper.split("-", 1)[0] in {"BTC", "ETH", "SOL", "ADA", "XRP", "DOGE"}:
        return MarketSymbol(raw=text, symbol=upper.replace("-USD", "/USDT"), asset_class="crypto", data_provider="ccxt", exchange="kraken")
    if upper in FOREX_SYMBOLS or upper.endswith("=X"):
        return MarketSymbol(raw=text, symbol=upper, asset_class="forex", data_provider="yfinance")
    if upper in YF_FUTURES or upper.endswith("=F"):
        return MarketSymbol(raw=text, symbol=upper, asset_class="future", data_provider="yfinance")
    if upper in ETF_SYMBOLS:
        return MarketSymbol(raw=text, symbol=upper, asset_class="etf", data_provider="yfinance")
    return MarketSymbol(raw=text, symbol=upper, asset_class="stock", data_provider="yfinance")


def resolve_asset_class(declared: object, symbols: list[object] | None = None) -> str:
    """Resolve a strategy market, with the declared class taking precedence.

    Research symbols are non-authoritative examples and may name an instrument
    outside the intended class. When a valid class is declared, those symbols
    cannot alter it or its canonical runtime batch. With no declaration, a class
    can be inferred only from a non-empty, single-class legacy universe.
    """
    raw_declared = str(declared or "").strip().lower()
    intended = ASSET_CLASS_ALIASES.get(raw_declared, raw_declared)
    universe = [str(symbol).strip() for symbol in (symbols or []) if str(symbol).strip()]
    symbol_classes = {classify_symbol(symbol).asset_class for symbol in universe}

    if intended in ASSET_CLASSES:
        return intended
    if len(symbol_classes) == 1:
        return next(iter(symbol_classes))
    if len(symbol_classes) > 1:
        raise ValueError("Strategy universe mixes asset classes without one valid declaration.")
    raise ValueError("Strategy needs a recognized asset_class or a non-empty homogeneous universe.")


def canonical_asset_batch(asset_class: str) -> tuple[str, ...]:
    """Return the immutable, code-owned full batch for one asset class."""
    normalized = ASSET_CLASS_ALIASES.get(str(asset_class).strip().lower(), str(asset_class).strip().lower())
    return DEFAULT_ASSET_BASKETS.get(normalized, ())


def basket_for_asset(
    asset_class: str,
    requested_symbols: list[str] | None = None,
    max_assets: int | None = None,
) -> list[str]:
    """Return the configured full basket, optionally capped for tests/tools.

    ``None`` or a non-positive cap means the complete configured universe.  A
    positive cap remains useful for focused tests and explicitly small ad-hoc
    runs, but can never expand beyond the configured class universe size.
    """
    requested = requested_symbols or []
    normalized_class = ASSET_CLASS_ALIASES.get(
        str(asset_class).strip().lower(), str(asset_class).strip().lower(),
    )
    defaults = canonical_asset_batch(normalized_class)
    # Full production mode is exact and research-independent: neither a Gemini
    # universe symbol nor a CLI seed may replace or reorder a canonical member.
    if max_assets is None or max_assets <= 0:
        return list(defaults)
    matches = [s for s in requested if classify_symbol(s).asset_class == normalized_class]
    limit = min(max_assets, len(defaults))
    if limit <= 0:
        return []
    basket: list[str] = []
    for symbol in [*matches, *defaults]:
        normalized = classify_symbol(symbol).symbol
        if normalized not in basket:
            basket.append(normalized)
        if len(basket) >= limit:
            break
    return basket or list(defaults[:limit])


def blind_batch(asset_class: str | None = None) -> list[str]:
    """Return the code-owned sampler for asset-agnostic sources.

    With ``asset_class`` the sampler is limited to that class's members. The
    builder tests ONE homogeneous asset class per batch
    (``codegen_builder._asset_batch_manifest``), so the full cross-asset sampler
    made every asset-agnostic strategy fail to converge before any test ran.
    """
    if asset_class is None:
        return list(BLIND_BATCH)
    normalized = ASSET_CLASS_ALIASES.get(str(asset_class).strip().lower(), str(asset_class).strip().lower())
    return [symbol for symbol in BLIND_BATCH if classify_symbol(symbol).asset_class == normalized]


def _source_symbols(spec: Mapping[str, object]) -> list[str]:
    """The source's own tickers, preferring the preserved research_symbols."""
    for key in ("research_symbols", "universe"):
        value = spec.get(key)
        if isinstance(value, (list, tuple)):
            return [str(symbol).strip() for symbol in value if str(symbol).strip()]
    return []


def resolve_asset_scope(spec: Mapping[str, object]) -> str:
    """Resolve how specifically the source named its market.

    An explicit ``asset_scope`` from research wins. Legacy specs predate the
    field, so infer: named source symbols imply a specific target, an isolated
    declared class implies a class-wide target, and neither implies a blind
    asset-agnostic read.
    """
    raw = str(spec.get("asset_scope", "")).strip().lower()
    scope = ASSET_SCOPE_ALIASES.get(raw, raw)
    if scope in ASSET_SCOPES:
        return scope
    if any(_source_symbols(spec)):
        return "specific"
    if str(spec.get("asset_class", "")).strip():
        return "class"
    return "any"


def _named_in_class(spec: Mapping[str, object], asset_class: str) -> list[str]:
    """The source's own symbols that actually belong to the intended class."""
    kept: list[str] = []
    for raw in _source_symbols(spec):
        market = classify_symbol(raw)
        if market.asset_class == asset_class and market.symbol not in kept:
            kept.append(market.symbol)
    return kept


def _class_peers(asset_class: str, exclude: set[str], count: int) -> list[str]:
    """A few canonical class members not already in ``exclude``."""
    if count <= 0:
        return []
    peers: list[str] = []
    for symbol in canonical_asset_batch(asset_class):
        if symbol not in exclude and symbol not in peers:
            peers.append(symbol)
        if len(peers) >= count:
            break
    return peers


def research_batch(
    spec: Mapping[str, object],
    cli_symbols: list[str] | None = None,
    max_assets: int | None = None,
    peer_count: int = 2,
) -> list[str]:
    """Pick a test batch from what the source actually named.

    - ``specific``: the source's own in-class tickers, plus a few canonical
      class peers as a robustness hedge against a mis-extracted benchmark.
    - ``class``: the full canonical batch for the declared class.
    - ``any``: a small blind sampler drawn from the declared class (the
      research spec always resolves one), since a batch is one asset class.

    An explicit operator ``cli_symbols`` seed is a manual override and wins over
    the source's scope entirely.
    """
    if cli_symbols:
        intended = resolve_asset_class(spec.get("asset_class"), spec.get("universe"))
        return basket_for_asset(intended, requested_symbols=cli_symbols, max_assets=max_assets)

    if resolve_asset_scope(spec) == "any":
        try:
            intended = resolve_asset_class(spec.get("asset_class"), spec.get("universe"))
        except ValueError:
            # No class at all (a validated research spec always has one): there
            # is nothing to narrow the cross-asset sampler to.
            return blind_batch()
        return blind_batch(intended) or basket_for_asset(intended, max_assets=max_assets)

    intended = resolve_asset_class(spec.get("asset_class"), spec.get("universe"))
    if resolve_asset_scope(spec) == "specific":
        named = _named_in_class(spec, intended)
        if named:
            return [*named, *_class_peers(intended, set(named), peer_count)]
        # No usable in-class ticker survived; fall back to the class batch.
    return basket_for_asset(intended, max_assets=max_assets)
