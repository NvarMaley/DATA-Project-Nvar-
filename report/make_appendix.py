"""Generate eight vector charts using the published evidence (OpenAI Codex).

From the repository root run python report/make_appendix.py > charts.tex
using requirements.txt. Upload charts.tex to the SIAM project and place
an input of charts after the bibliography, before the document ends.
"""
from collections import Counter
import json

import duckdb
import numpy as np

from make_exhibits import ROOT, Picture, rows

BLUE, GREEN, RED = "inkblue", "tealblue", "rustred"


def panel(title, note):
    p = Picture(104)
    p.label(0, 98, r"\textbf{" + title + "}", "l")
    p.label(348, 98, note, "r")
    return p


def finish(p, caption):
    print(r"\par\medskip\noindent\begin{minipage}{\linewidth}\centering")
    print(*p.draw(), sep="%\n")
    print(r"\par\raggedright\footnotesize " + caption + r"\par\end{minipage}\par")


def bars(p, labels, series, maximum, fmt):
    """Zero-based horizontal bars. Values are shown at each end."""
    for i, label in enumerate(labels):
        y = 87 - (i + .5) * 86 / len(labels)
        p.label(0, y, label, "l")
        for j, (data, colour) in enumerate(series):
            v = data[i]
            assert 0 <= v <= maximum
            length = 219 * v / maximum
            h = y + (len(series)-1-2*j)*4.6
            p.rule(80, h, length, color=colour, width=4)
            p.label(304, h, fmt.format(v), "l")
    p.rule(80, 1, 86, vertical=True)


def trend(p, series, ticks, labels):
    for tick, label in ticks:
        p.rule(31, tick, 310)
        p.label(26, tick, label, "r")
    for x, label in labels:
        p.label(31+x*310, 5, label)
    for data, colour in series:
        for i, (a, b) in enumerate(zip(data, data[1:])):
            step = 310/(len(data)-1)
            x = 31+i*step
            p.art.append(rf"{{\color{{{colour}}}\linethickness{{.85pt}}\qbezier"
                         rf"({x:.2f},{a:.2f})({x+step/2:.2f},{(a+b)/2:.2f})"
                         rf"({x+step:.2f},{b:.2f})}}")
        p.dot(341, data[-1], colour)


def development():
    print(r"\clearpage\section{Graphical evidence}\label{app:charts}")
    # Use daily observations, avoiding option-count weighting.
    vix = duckdb.execute("""
        SELECT year(d), median(lag_vix)
        FROM read_parquet(?) GROUP BY 1 ORDER BY 1
        """, [str(ROOT / "evidence/02/curve_inputs.parquet")]).fetchall()
    assert [r[0] for r in vix] == list(range(2010, 2023))
    p = panel("B.1   Volatility during the SPX sample", "Median prior VIX close")
    trend(p, [(np.array([r[1] for r in vix])*2.3+15, BLUE)],
          [(15+2.3*i, str(i)) for i in range(0,31,10)],
          [(i/12, str(2010+i)) for i in range(0,13,2)])
    finish(p, "The annual median rose sharply in 2020. Each scheduled SPX session contributes one prior close, regardless of how many contracts traded.")

    clean = json.loads((ROOT/"evidence/02/summary.json").read_text())
    counts = dict((r[0], r[1]) for r in clean["waterfall"])
    data = [counts.pop(k) for k in ("maturity","moneyness","zero_bid","spread")]
    data.append(sum(counts.values()))
    assert sum(data)+clean["retained"] == clean["raw"] == 27094788
    p = panel("B.2   Why quotes left the sample", "Millions of option sides")
    bars(p, ["Maturity","Moneyness","Zero bid","Spread","Other screens"],
         [(np.array(data)/1e6, RED)], 4, "{:.2f}")
    finish(p, "Of 27.09 million sides in 2010--2022, 16.50 million survived the initial screens. Each exclusion counts once, under the first rule it failed.")

    fits = rows("evidence/calibration/fits.csv")
    engines = [Counter(r["status"] for r in fits if r["engine"]==k)
               for k in ("scalar","guarded")]
    assert all(sum(c.values()) == 3272 and c["missing"]+c["insufficient"]==138 for c in engines)
    p = panel("B.3   Calibration outcomes", "Share of 3,134 eligible days")
    for i,(name,c) in enumerate(zip(["Classical","Guarded"],engines)):
        y = 70-35*i
        p.label(0,y,name,"l")
        x = 55
        for k,col in zip(["converged","budget","failed"],[GREEN,BLUE,RED]):
            w = 246*c[k]/3134
            p.rule(x,y,w,color=col,width=10)
            x += w
        p.label(308,y,rf"{100*c['converged']/3134:.1f}\%","l")
    p.label(55,9,r"\textcolor{tealblue}{Converged}\qquad\textcolor{inkblue}{Call limit}\qquad\textcolor{rustred}{Failed}","l")
    finish(p, "Guarded Heston converged on 117 more days. The percentages refer to convergence. Neither method was evaluated on the 138 missing or insufficient sessions.")

    with np.load(ROOT/"evidence/mlp/14.npz") as f:
        epochs, train, valid = f["history"].T
        assert f["best_epoch"] == np.argmin(valid)+1 == 98
    p = panel("B.4   Learning over 100 epochs", r"Mean squared error, log scale")
    trend(p, [(15+22*(np.log10(d)+7),c) for d,c in [(train,GREEN),(valid,RED)]],
          [(15+22*i,rf"$10^{{{i-7}}}$") for i in range(4)],
          [((i-1)/99,str(i)) for i in [1,20,40,60,80,100]])
    finish(p, r"\textcolor{tealblue}{Training} and \textcolor{rustred}{validation} errors track closely over 100 epochs. Validation error reached its minimum at epoch 98. The loss measures squared errors in the scaled price correction.")


def results():
    print(r"\clearpage\noindent\textbf{Pricing and hedging outcomes}\par")
    rec = json.loads((ROOT/"evidence/time14.json").read_text())["settings"]
    grid = {r["size"]:r["cpu_ratios"] for r in rec if r["task"]=="price_delta"
            and r["geometry"]=="heterogeneous" and r["complete_coverage"]}
    assert sorted(grid)==[1,64,1024,4096]
    p = panel("B.5   CPU time for prices and deltas", r"Multiple of MLP time")
    bars(p, [f"{n:,} contracts" if n>1 else "1 contract" for n in sorted(grid)],
         [([grid[n][k+"_over_mlp"]["median"] for n in sorted(grid)],c)
          for k,c in [("scalar",BLUE),("guarded",GREEN)]],64,"{:.2f}")
    finish(p, r"Each mixed batch compares \textcolor{inkblue}{classical} (top) and \textcolor{tealblue}{guarded Heston} (bottom) with the same MLP baseline of one. The speed advantage depends on batch size. Training is excluded.")

    market = rows("evidence/market23/summary.csv",window="full",sample="compatible")
    p = panel("B.6   Distance from market quotes", "2023 mean absolute error in SPX points")
    values = []
    for k in ("scalar","guarded","mlp"):
        pair = [next(r for r in market if r["panel"]==panel_id and r["method"]==k)
                for panel_id in ("fixed","own")]
        assert all(int(r["days"])==249 and int(r["matched"])==803895 for r in pair)
        values.append([float(r["mae"]) for r in pair])
    bars(p, ["Classical","Guarded","MLP"],list(zip(np.array(values).T,[BLUE,GREEN])),3,"{:.3f}")
    finish(p, r"With \textcolor{inkblue}{common parameters} (top), the network misses quotes by more. \textcolor{tealblue}{Refitting each model} (bottom) narrows the gap. Each of the 249 sessions carries equal weight.")

    with np.load(ROOT/"evidence/confirmation/hedge16.npz") as f:
        x = f["losses"][:,0,1]
    h,m = x[1:,np.isfinite(x).all(axis=0)]
    assert len(h)==29603
    p = panel("B.7   The upper tail of simulated losses", "USD per short call")
    q = np.linspace(.90,.995,96)
    trend(p, [(15+np.quantile(d,q)*.0115,c) for d,c in [(h,BLUE),(m,GREEN)]],
          [(15+.0115*i,f"{i:,}") for i in range(0,6001,2000)],
          [((i-90)/9.5,str(i)) for i in [90,92,94,96,98,99.5]])
    finish(p, r"At each percentile shown, the \textcolor{tealblue}{MLP} loss lies below \textcolor{inkblue}{guarded Heston} on 29,603 matched paths with daily trading costs. Table 3 averages the worst outcomes beyond a cutoff.")

    p = panel("B.8   Hedging across VIX ranges", r"Change in 95\% ES vs. guarded Heston (USD)")
    comparisons = rows("extensions/evidence/18c/result/contrasts.csv",reference="guarded")
    zero = 268
    p.rule(zero,3,83,vertical=True,color=BLUE)
    for i,label in enumerate([r"VIX $<20$",r"$20\leq$ VIX $<30$",r"VIX $\geq30$"]):
        p.label(0,73-29*i,label,"l")
        for j,(k,c) in enumerate([("mlp",GREEN),("projection1",RED)]):
            r, = [r for r in comparisons if r["group"]==str(i) and r["first"]==k]
            assert int(r["dates"])==10
            gap = float(r["gap"])
            y=78-29*i-10*j
            p.rule(min(zero,zero+gap*.07),y,abs(gap)*.07,color=c,width=4)
            p.label(342,y,f"$ {gap:+.0f} $","r")
    finish(p, r"Negative values favour the alternative. Across ten calibrations per group, the \textcolor{tealblue}{MLP} (top) loses its average advantage at high VIX. The \textcolor{rustred}{covariance hedge} (bottom) retains it. These comparisons are exploratory.")


if __name__ == "__main__":
    print("% Generated by report/make_appendix.py using the archived results.")
    development()
    results()
