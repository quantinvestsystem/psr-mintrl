# psr-mintrl

Is a backtest result distinguishable from luck, and if not, how many more trades does it need?

This library computes the **probabilistic Sharpe ratio (PSR)**, the **minimum track record length (MinTRL)** and the **deflated Sharpe ratio (DSR)** of a list of closed trades, as defined by Bailey and López de Prado (2012, 2014). Python and JavaScript, no dependencies, same results to 1e-15.

**Try it without code:** [PSR and MinTRL calculator](https://quantinvest.co/tools/psr-calculator/). Paste your trade results or four numbers from a MetaTrader 5 report. It runs the same formulas in your browser.

## Why per trade

A backtest is a sample of trades. The question is whether the average trade is above zero (or above a benchmark) by more than the sample could produce by chance. PSR answers it with the number of trades, their skewness and their fat tails, without annualizing anything. MinTRL turns it around: how many trades this Sharpe ratio needs to reach the chosen confidence.

## Python

```bash
pip install "git+https://github.com/quantinvestsystem/psr-mintrl#subdirectory=python"
```

```python
from psr_mintrl import analyze, deflated, from_report_averages

trades = [125.40, -62.10, -58.00, 210.75, ...]   # closed-trade results: money, percent or R
res = analyze(trades, sr_benchmark=0.0, confidence=0.95)

res.sr            # Sharpe ratio per trade, not annualized
res.psr           # probability that the true SR per trade is above the benchmark (None below 30 trades)
res.min_trl       # trades needed at this SR (None if SR <= benchmark)
res.more_trades   # how many more than you have
res.verdict       # "too_few" | "no_edge" | "inconclusive" | "distinguishable" | "cannot_assess"

# after trying 25 variants and keeping the best one:
d = deflated(trades, n_trials=25)                  # or sr_variance=<variance of the 25 per-trade SRs>
d.sr0             # SR the best of 25 no-edge variants would show by luck
d.dsr             # probability that the true SR per trade is above sr0
d.result.more_trades   # trades still needed after deflation
```

## JavaScript

```js
const { analyze, deflated, fromReportAverages } = require("./js/psr-mintrl.js");  // or <script>: window.PsrMinTrl
const res = analyze([125.40, -62.10, -58.00, 210.75 /* ... */], 0, 0.95);
// res.sr, res.psr, res.minTrl, res.moreTrades, res.verdict
const d = deflated(trades, 25);  // optional 3rd argument: variance of the trials' SRs
// d.sr0, d.dsr, d.result.moreTrades
```

## Formulas

For `n` trade results with mean `m` and sample standard deviation `s` (ddof = 1):

- `SR = m / s`
- `G1`: unbiased skewness, `K`: unbiased, non-excess kurtosis (as `scipy.stats.skew(bias=False)` and `scipy.stats.kurtosis(fisher=False, bias=False)`)
- `D = 1 − G1·SR + (K − 1)/4 · SR²`
- `PSR(SR*) = Φ( (SR − SR*) · √(n − 1) / √D )`
- `MinTRL(SR*, p) = 1 + D · ( Φ⁻¹(p) / (SR − SR*) )²`

| Situation | Result |
|---|---|
| fewer than 30 trades | PSR not reported (`None` / `null`); MinTRL still computed from 4 trades |
| all trades equal | `cannot_assess`, reason `constant` |
| `D ≤ 0` | `cannot_assess`, reason `irregular` |
| `SR ≤ SR*` | PSR reported, MinTRL `None`: no number of trades is enough |
| NaN or infinite values | left out and counted in `skipped` |

## Deflated Sharpe ratio: when you tried more than one variant

Keep the best of `N` optimization runs and its Sharpe ratio is inflated by the selection. The DSR (Bailey and López de Prado, 2014) raises the benchmark to the Sharpe ratio the best of `N` variants **without** any edge would be expected to show, then computes PSR against it:

- `SR0 = √V · ( (1 − γ) · Φ⁻¹(1 − 1/N) + γ · Φ⁻¹(1 − 1/(N·e)) )`, `γ` = Euler–Mascheroni constant
- `DSR = PSR(SR0)`; `MinTRL(SR0)` is the track record still needed after deflation

`V` is the variance of the per-trade Sharpe ratios of all `N` trials. Pass it (`sr_variance`) when you have the trials. Without it the library assumes every trial was noise with as many trades as the selected one, `V = 1/(n − 1)`, the sampling variance of the per-trade SR at zero. The measured variance can be larger or smaller (close variants of one idea spread less), so use it when you have it. `N = 1` gives `SR0 = 0` and DSR equals PSR. `SR0` is an approximation of the expected maximum (for `N = 1000` it gives 3.25 √V). It counts independent trials: correlated variants count as fewer, and the honest `N` is yours to estimate.

## Four numbers from an MT5 report

If you only have the report summary, `from_report_averages(total_trades, profit_trades_pct, avg_profit, avg_loss)` (JS: `fromReportAverages`) builds a trade list in which every win equals the average win and every loss the average loss. Real trades vary more than that, so the Sharpe ratio comes out as an upper limit: **PSR is optimistic and MinTRL a lower bound.** Use the full trade list when you can.

Do not use the report's own "Sharpe Ratio" here. The Strategy Tester computes it on a different scale, not per trade.

## What it cannot tell you

The calculation trusts the trades it is given. PSR and MinTRL assume one strategy tested once; DSR corrects for many tested variants only as well as `N` and `V` are honest. Trades are assumed independent of each other: several positions open at once behave like one larger trade, so the real evidence is weaker than the count suggests. Wrong costs in the backtest change every number.

## Tests

`test-vectors.json` holds five cases (A–E) with expected values from an independent reference in NumPy and SciPy (`tools/make_vectors.py`), each also deflated for 1, 10 and 100 trials. Both implementations must match them to 1e-8 (SR, skewness, kurtosis), 1e-6 (PSR, MinTRL, DSR) and 1e-10 (SR0).

```bash
cd python && python -m unittest -v
cd js && npm test
```

An MQL5 version for MetaTrader 5 is being prepared for the MQL5 Code Base and will be checked against the same vectors.

## Support and changes

Questions, wrong results and feature requests: [GitHub issues](https://github.com/quantinvestsystem/psr-mintrl/issues). A report of a wrong number is most useful with the trade list and the value you expected. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Reference

Bailey, D. H. and López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk*, 15(2), 3–44.

Bailey, D. H. and López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio Management*, 40(5), 94–107.

## License

MIT. Maintained by [Quant Invest System](https://quantinvest.co/).
