<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/landing-dark.png">
    <img src="docs/images/landing-light.png" width="880" alt="The Portfolio Lab opening page: the model equations beside the annual volatility budget and the holding limit.">
  </picture>
</p>

<h1 align="center">Portfolio Lab</h1>

<p align="center"><b>The efficient frontier. Put to the test.</b></p>

<p align="center">
  A native desktop app that builds a mean–variance portfolio from US stock prices,<br>
  shows exactly how it chose every weight, then tests the method on prices it never saw.
</p>

<p align="center">
  <a href="https://github.com/sammcentee/efficientfrontier/releases/latest"><b>Download for Windows</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://github.com/sammcentee/efficientfrontier/releases/latest"><b>Download for Linux</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#build-from-source">Build from source</a>
</p>

<br>

## Method first.

Before a single weight appears, Portfolio Lab walks through how the portfolio was chosen. Five steps, each with the real inputs of your study: the stocks and the dates, the estimates, the limits, the tests, and the equations behind them.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/method-dark.png">
    <img src="docs/images/method-light.png" width="880" alt="How this portfolio was chosen: five numbered steps with the inputs of the demo study.">
  </picture>
</p>

## Honest about alpha.

Every fit is tested on later prices that it did not see. A regression of those returns measures alpha against equal-weight stocks, SPY, and QQQ. When the edge is not there, Portfolio Lab says so. Then it shows why, with the study's own numbers: how much of the past is noise, whether past winners stayed ahead, and how large an alpha the test could detect.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/verdict-dark.png">
    <img src="docs/images/verdict-light.png" width="880" alt="The verdict section: out of sample, the method shows no reliable alpha, with the alpha table.">
  </picture>
  <br>
  <sub>Screenshots show the built-in synthetic demo, not market data.</sub>
</p>

> **What the data says.** In a five-year study of 502 S&P 500 and Nasdaq-100 stocks, through 13 November 2026, the chosen weights beat equal-weight stocks by 42.4 points a year on the dates that chose them. On the dates that followed, they trailed by 0.4 points. Alpha against equal weights: −2.0% a year, with a t-statistic of −0.16. Past winners did not stay ahead: the rank correlation of past and later stock returns averaged 0.04.

## Your holdings, at a glance.

The latest weights come last, after the evidence. An interactive ring shows the whole portfolio. Point to a slice for the company and its weight. Select a slice to go straight to the company's card.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/holdings-dark.png">
    <img src="docs/images/holdings-light.png" width="880" alt="The latest fitted holdings as a ring chart, with the company and weight of one slice.">
  </picture>
</p>

## Native. Private. Ready offline.

<table>
  <tr>
    <td width="33%" valign="top"><b>Its own window.</b><br>WebView2 on Windows, WebKitGTK on Linux. No browser, no Python, no Docker.</td>
    <td width="33%" valign="top"><b>No network port.</b><br>The pages come from inside the program. The app collects no usage statistics.</td>
    <td width="33%" valign="top"><b>Works offline.</b><br>The synthetic demo and your own CSV files need no internet after the first build.</td>
  </tr>
  <tr>
    <td valign="top"><b>Dark by default.</b><br>One click for the light theme. The app keeps your choice.</td>
    <td valign="top"><b>Every step visible.</b><br>Typeset equations for the optimizer, the budget, the accounting, and the metrics.</td>
    <td valign="top"><b>Take it with you.</b><br>Export an offline HTML report with the exact input and result CSVs.</td>
  </tr>
</table>

## Tech specs

| | |
| :-- | :-- |
| **Objective** | Highest fitted annual mean return |
| **Limits** | Long only · weights sum to 100% · holding limit, 10% by default · volatility budget, starting at QQQ's latest one-year volatility |
| **Estimates** | Sample means and sample covariance, without shrinkage |
| **Solver** | Clarabel |
| **Tests** | Five walk-forward windows · one 70/30 buy-and-hold replay |
| **Alpha** | Ordinary least squares against equal-weight stocks, SPY, and QQQ |
| **Trading costs** | 0.10% on each purchase. No later trades |
| **Stock lists** | S&P 500 + Nasdaq-100 · Nasdaq-100 · your own tickers · the original 60 holdings · CSV upload · synthetic demo |
| **Systems** | Windows 10 or 11, 64-bit · Linux, 64-bit, with WebKitGTK 4.1 |
| **Also included** | `efficient-frontier`, the same model on the command line |

## Get started

### Download

Get the latest version from [Releases](https://github.com/sammcentee/efficientfrontier/releases/latest).

| System | File | Then |
| --- | --- | --- |
| Windows 10 or 11, 64-bit | `portfolio-lab-…-windows-x86_64.zip` | Extract it. Double-click `Portfolio Lab.exe`. |
| Linux, 64-bit | `portfolio-lab-…-linux-x86_64.tar.gz` | Extract it. Run `./portfolio-lab`. |

The Windows app uses the Microsoft Edge WebView2 Runtime, which Windows 11 includes. The Linux app uses the system's WebKitGTK 4.1: on Debian or Ubuntu, install `libwebkit2gtk-4.1-0`; on Arch, install `webkit2gtk-4.1`. Each package also contains the `efficient-frontier` command-line program and the license notices, and `SHA256SUMS` lists the archive hashes.

The programs have no code signature, so Windows SmartScreen can warn about a downloaded copy. Select **More info**, then **Run anyway**.

### Build from source

Install Rust 1.90 or newer with [rustup](https://rustup.rs). Rust also needs a C compiler and linker, and Linux needs the WebKitGTK 4.1 files for the window. Then [download and extract the repository](https://github.com/sammcentee/efficientfrontier/archive/refs/heads/main.zip).

| System | Install first | Start the app |
| --- | --- | --- |
| Windows | Microsoft C++ build tools with "Desktop development with C++". The rustup installer offers them. | Open `Start Portfolio Lab.bat`. |
| macOS | Xcode Command Line Tools. Run `xcode-select --install`. | Open `Start Portfolio Lab.command`. |
| Linux | A C compiler and WebKitGTK 4.1. Debian or Ubuntu: `sudo apt install build-essential libwebkit2gtk-4.1-dev`. Arch: `sudo pacman -S --needed base-devel webkit2gtk-4.1`. | Run `bash run.sh` from the project folder. |

The first start compiles the app. It needs internet access and takes a few minutes. Later starts are fast. Close the window to stop the app.

```bash
git clone https://github.com/sammcentee/efficientfrontier.git
cd efficientfrontier
bash run.sh
```

The [user guide](docs/USER_GUIDE.md#setup-and-troubleshooting) covers setup errors and platform limits.

## Run a study

1. Read the model on the opening page. Open **Settings** to choose stocks and history, or select the **Demo** stock source.
2. Set **Annual volatility budget** and **Holding limit**.
3. Select **Build portfolio**, or press **Ctrl+Enter**.
4. Read how the method chose the portfolio and whether it beat simple alternatives on later prices. Then inspect the latest holdings and their fitted frontier.
5. Select **Export** to save the offline report and the exact input and result CSVs.

The volatility budget starts at QQQ's latest one-year annualized volatility, with its price date shown. This reference is separate from the stock fit window, and your edits take precedence. If the reference is unavailable, the app labels its 20% manual fallback. A 10% holding limit needs at least ten eligible stocks, and the six-asset synthetic demo uses a 20% limit.

## Under the hood

The optimizer maximizes the estimated annual arithmetic mean return. Weights are long only, sum to 100%, and obey the holding limit. The volatility budget limits the covariance-based estimate, not future volatility or losses. The objective is not CAGR or maximum Sharpe. The [R comparison](docs/R_METHOD.md) explains the original method, its return-formula error, and the corrected stock-only results.

| Assumption | Value |
| --- | --- |
| Initial training / later test | First 70% / final 30% of return observations |
| Walk-forward tests | Fits on the first 50%, 60%, 70%, 80%, and 90% of returns. Each holds through the next tenth only |
| Holding rule | Fit once, buy once, then let weights drift |
| Execution | Close after the last price used in the fit |
| Trading fees | 0.10% of the initial purchase. No later trades or terminal sale |
| Covariance | Ordinary sample covariance, without shrinkage |

The first test interval stays in cash at zero interest. The model omits taxes, currency conversion, and market impact. The [method reference](docs/BACKTESTING.md#portfolio-model) gives the equations, the accounting, and the [alpha test](docs/BACKTESTING.md#out-of-sample-alpha).

**The latest fit includes the replay dates. The replay did not use the latest holdings.** The latest fit chooses one allocation from all supplied history. The replay buys one allocation from the initial training sample, then holds it through the later prices without rebalancing.

<details>
<summary><b>What each result means</b></summary>
<br>

| Result | Meaning |
| --- | --- |
| Fitted annual mean | Average return from a fit's history, using its target weights, before fees |
| Fitted volatility | Sample volatility from the fit's dates and target weights; the budget applies to this estimate |
| Fitted frontier | Best estimated stock returns across risk levels, with SPY/QQQ as separate reference points |
| In sample | Buy-and-hold result of an allocation on the same dates that chose it, measured from the purchase close |
| Out of sample | Buy-and-hold result of an allocation on later dates that its fit did not use, measured from the purchase close |
| Historical replay | Net performance of the initial allocation, bought once and held through later prices |
| Latest holdings | A new fit using all supplied history; these weights did not produce the earlier test |
| Alpha | Annual return that a reference does not explain, from a regression of the walk-forward returns. A t-statistic of about 2 or more is the usual sign that it is not chance |

Equal-weight stocks, SPY, and QQQ also buy once and hold. The equal-weight reference starts with equal weights but lets them drift. Within the replay, all comparisons use the same dates and fee rate, but their risks can differ.

</details>

## Command line

The same model runs without the window:

```bash
# Offline demo
cargo run --release --bin efficient-frontier -- --target-volatility .20 --max-weight .20

# Supplied stock prices, with at least ten eligible stocks
cargo run --release --bin efficient-frontier -- --csv data/prices.csv --target-volatility .20
```

The first run compiles the program. Output goes to `results/latest/`; use `--output` to keep separate studies. Reports contain the input prices, so keep private data in the ignored `data/` or `private/` folders. The downloads include the same program as `efficient-frontier` (`efficient-frontier.exe` on Windows).

## The fine print

- The tests describe history. They are not a forecast or proof of future outperformance.
- Current member lists and complete-history requirements favor companies that survived. Prior review of the test dates also limits their value as new evidence.
- The Windows Save dialog, macOS, and a Linux desktop with a GPU are not tested.
- The software license does not grant rights to download or redistribute market data.

## Learn more

- [User guide](docs/USER_GUIDE.md): inputs, settings, reports, and the separate legacy tools.
- [Model and accounting](docs/BACKTESTING.md): optimization, trade timing, fees, metrics, and the alpha test.
- [Benchmarks](docs/BENCHMARKS.md): SPY and QQQ comparisons and their limits.
- [Contributing](CONTRIBUTING.md): development setup and checks.
- [Validation record](docs/VALIDATION.md): dated checks and limitations.

The original `Efficient Frontier v1.12.R` and `spy_holdings.ods` remain as historical files; R is not required. The Rust version replaced the Python release, and Git history keeps the last Python release at commit `2e5f21c`. Earlier findings remain in the [stock study](docs/HOLDINGS_STUDY.md) and the [research archive](research/README.md).

Code and documentation use the [MIT License](LICENSE). [Third-party terms](THIRD_PARTY_NOTICES.md) still apply.
