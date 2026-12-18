# Changelog

## 0.1.0 (2026-11-24)

- Probabilistic Sharpe ratio (PSR) and minimum track record length (MinTRL) per trade, Python and JavaScript, no dependencies.
- `from_report_averages` / `fromReportAverages`: a trade list from four numbers of a MetaTrader 5 report summary (optimistic PSR, lower-bound MinTRL, documented).
- Shared test vectors A–E from an independent NumPy/SciPy reference (`tools/make_vectors.py`); both implementations must match them.
- CI: Python 3.10 and 3.13, Node; Python 3.10+ required.
