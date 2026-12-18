# Changelog

## 1.1.0 (unreleased)

- Deflated Sharpe ratio (Bailey and López de Prado, 2014): `deflated` / `dsr` / `expected_max_sr` (JS: `deflated`, `dsr`, `expectedMaxSr`). PSR, MinTRL and the trades still needed, all against the expected best SR of `N` no-edge trials; trial variance measured or, by default, assumed from the selected strategy's trade count (documented).
- Test vectors: every case also deflated for 1, 10 and 100 trials (reference: NumPy/SciPy); existing expected values unchanged.
- README: support route (GitHub issues) and this changelog.

## 1.0.0 (2026-11-24)

- Probabilistic Sharpe ratio (PSR) and minimum track record length (MinTRL) per trade, Python and JavaScript, no dependencies.
- `from_report_averages` / `fromReportAverages`: a trade list from four numbers of a MetaTrader 5 report summary (optimistic PSR, lower-bound MinTRL, documented).
- Shared test vectors A–E from an independent NumPy/SciPy reference (`tools/make_vectors.py`); both implementations must match them.
- CI: Python 3.10 and 3.13, Node; Python 3.10+ required.
