"""Shared evidence checks and displays for chapters 18a and 18b.

The notebooks declare their own policy sets and primary comparisons. Only
the optional reconstruction runs training. OpenAI Codex assisted.
"""
import os
import subprocess
import sys

from IPython.display import SVG, display
import numpy as np
import pandas as pd

import policies18 as p
from public18 import replay
from review18 import read, review


def load_evidence(root):
    """Check the compact release and report training and transfer provenance."""
    if root.resolve() != p.ROOT:
        raise ValueError("Restart the kernel in the intended repository")
    folder=root/'extensions/evidence/18'
    history, updates, freeze, results, costs, gaps=replay(folder)
    env=read(folder/'transfer/environment.json')
    training=read(folder/'selection/training.json')
    print('Training jobs', len(training), 'checkpoints', len(history), 'updates', len(updates))
    print('Development parameters and premium',p.inputs()[:2])
    print('Transfer inputs', env)
    print('Total measured training and validation job-seconds', round(history.query('paths==100000').seconds.sum(),2))
    print('Original delta losses use the independent confirmation premium. Only extension outputs are written during reconstruction.')
    display(pd.DataFrame(training)[['python','numpy','torch','platform','cpu']].drop_duplicates())
    return folder, history, updates, freeze, results, costs, gaps


def training_summary(history, updates, freeze, methods):
    """Show learning diagnostics and validation selection before transfer."""
    h=history[history.method.isin(methods)].copy()
    h['actual_width']=np.where(h.method.eq('ff_es'),2*h.width+3,h.width)
    display(h.groupby(['method','actual_width','parameters','paths']).agg(
        seeds=('seed','count'),mean_ES95=('es95','mean'),seed_SD=('es95','std'),
        turnover=('turnover','mean'),flagged=('flagged','sum'),mean_elapsed_seconds=('seconds','mean')).round(3))
    display(updates[updates.job.isin(h.job)].groupby('job').agg(
        avg_reward=('mean_reward','mean'),max_gradient_norm=('gradient_norm','max'),
        fraction_clipped=('clipped','mean'),saturation=('saturation','mean')).round(4))
    print('Retained jobs by validation rule', {k:freeze['chosen'][k] for k in methods})
    sizes=h[['method','width','parameters']].drop_duplicates().pivot(index='width',columns='method',values='parameters')
    if 'ff_es' in sizes:
        sizes['FF minus LSTM parameters']=sizes.ff_es-sizes.lstm_es
    display(sizes)
    for method in methods:
        ratio=updates[updates.job.isin(freeze['chosen'][method])].clipped.mean()
        print(f'{method} had {ratio:.1%} of selected runs’ updates clipped.')


def transfer_summary(results, methods):
    """Retain the complete-case and available-case denominators separately."""
    include=methods+['scalar','guarded','MLP','unhedged','half']
    base=results[results.method.isin(include)]
    cols=['n','mean_loss','es95','es99','fees','turnover','raw_turnover','saturation']
    display(base.groupby(['coverage','method'])[cols].mean().round(3))
    display(base[base.coverage=='common'][['method','seed']+cols].round(3))
    return include


def forest(df):
    edge=max(1.,abs(df[['low','high','gap']]).to_numpy().max())
    x=lambda value: 505+210*value/edge
    H=70+28*len(df)
    g=[f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{H}" viewBox="0 0 900 {H}">',
       f'<rect width="900" height="{H}" fill="white"/>',
       '<g font-family="sans-serif" font-size="13" fill="#163145">',
       '<text x="16" y="20" font-weight="bold">ES95 difference in USD per contract, 95% paired interval</text>',
       f'<path d="M505,32V{H-24}" stroke="#71808a" stroke-dasharray="4 3"/>']
    for i,row in enumerate(df.itertuples()):
        y=46+i*28
        g.extend([f'<text x="16" y="{y+5}">{row.policy} minus {row.reference}</text>',
                  f'<path d="M{x(row.low)},{y} H{x(row.high)}" stroke="#146874" stroke-width="2"/>',
                  f'<circle cx="{x(row.gap)}" cy="{y}" r="4" fill="#146874"/>',
                  f'<text x="739" y="{y+5}">{row.gap:+.2f}</text>'])
    for v in [-edge,0,edge]:
        g.append(f'<text x="{x(v)}" y="{H-5}" text-anchor="middle">{v:.0f}</text>')
    return SVG(''.join(g+['</g></svg>']))


def paired_intervals(gaps, methods, include):
    """Display the stored seed-mean contrasts with pointwise paired intervals."""
    comparisons=gaps[gaps.policy.isin(methods)&gaps.reference.isin(include)]
    display(comparisons.round(3))
    display(forest(comparisons))
    return comparisons


def describe_primary(comparisons, primary):
    """Separate path uncertainty from variation across fitted policy seeds."""
    r=comparisons[(comparisons.policy==primary[0])&(comparisons.reference==primary[1])].iloc[0]
    direction='lower' if r.gap<0 else 'higher' if r.gap>0 else 'unchanged'
    print(f'{r.policy} versus {r.reference} on {r.n:,} common paths, ES95 is {direction} by USD {abs(r.gap):,.2f}.')
    print(f'Paired interval [{r.low:,.2f}, {r.high:,.2f}]. Training-seed SD USD {r.seed_sd:,.2f}.')
    print('The interval spans zero.' if r.low<=0<=r.high else 'The pointwise interval excludes zero.')


def cost_sensitivity(costs, include):
    """Average the seed-specific ES estimates on the common paths."""
    stress=costs[(costs.coverage=='common')&costs.method.isin(include)]
    display(stress.pivot_table(index='method',columns='scenario',values='es95',aggfunc='mean').round(2))


def reconstruct(root, folder, *, verify_policies=False, rebuild=False):
    """Optionally replay all fitted actions or rebuild the shared 30 jobs.

    Verification uses the archived final weights. Rebuilding trains in a
    separate interpreter, then selects, transfers and reviews in the base
    environment. Existing reconstruction directories are never overwritten.
    """
    if verify_policies:
        replay(folder, full=True)
    if not rebuild:
        return
    train_python = os.environ["SPX_TRAIN_PYTHON"]
    dest = folder.parent / "18_reconstruction"
    dest.mkdir(exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

    def run(executable, program, *args):
        subprocess.run([executable, root / "extensions" / program, *args],
                       cwd=root, env=env, check=True)

    run(train_python, "tests/test_policies18.py")
    run(sys.executable, "tests/test_evaluate18.py")
    for job in range(30):
        run(train_python, "scripts/policies18.py", "train",
            "--job", str(job), "--out", dest / "jobs")
    run(sys.executable, "scripts/evaluate18.py", "select",
        "--jobs", dest / "jobs", "--out", dest / "selection")
    run(sys.executable, "scripts/evaluate18.py", "transfer",
        "--jobs", dest / "jobs", "--selected", dest / "selection",
        "--out", dest / "transfer")
    display(review(dest, full=True)[-1])
