"""Build both standalone English policy notebooks. OpenAI Codex assisted."""
from pathlib import Path
from nbformat import v4 as n, write
from nbclient import NotebookClient
import argparse

ROOT=Path(__file__).resolve().parents[2]
EXT=ROOT/'extensions'


def build(rl=False):
    name='18b_policy' if rl else '18a_lstm'
    title='18b · Learning to hedge from rewards' if rl else '18a · Does recurrent memory help a short-call hedge?'
    question=('At the same simulation budget, can a recurrent policy trained with a score-function gradient control terminal tail risk as well as a differentiable recurrent hedge?' if rl else
              'Does a recurrent hedge reduce average losses in the worst 5% of risk-neutral scenarios relative to a similarly sized network without a hidden state?')
    theory=('''The policy samples $u$ from a Gaussian around the network output with standard deviation 0.12. Its bounded action is $a=\\tanh u$. The log density is the Gaussian log density minus $\\log(1-a^2)$. Stop the gradient through sampled actions, rewards and account balances while keeping the hidden-state graph. The only reward is the negative terminal objective. The discount factor is one because cash already earns interest.

Multiply the sum of log densities by the detached difference between episode cost and its leave-one-out batch baseline. Minimise the batch mean of these products. The other episodes are independent of this action. Optimise the tail threshold by its direct derivative. At evaluation deploy the deterministic squashed mean. A stochastic training optimum need not optimise this deployment rule. Lecture 13 motivates policy gradients.''' if rl else
            '''Input, forget, candidate and output gates update an LSTM cell and a hidden state for each path. Map its output through a linear head and tanh. Differentiate the whole 30-step terminal objective through recurrent dynamics, trade costs and financing. Compare a two-hidden-layer tanh network with 67 or 131 units per layer. This control still observes previous holdings and cash, so it has some historical information. Lecture 8 motivates recurrence and backpropagation through time.''')
    cells=[]
    def md(x): cells.append(n.new_markdown_cell(x))
    def code(x): cells.append(n.new_code_cell(x))
    md(f'''# {title}

{question}

**Exploratory transfer study.** Existing 2023 simulation outcomes were known before this extension. The original study and release G1 are unchanged. These scenarios concern one synthetic SPX contract under a calibrated model. They cannot establish real-world profitability. OpenAI Codex assisted with planning, implementation and verification.

## 1 · Replay and evidence checks

Run all cells from the repository or this notebook directory. The default path needs the parent requirements and saved arrays. It checks the public receipt, selected final networks and all summary file hashes, recomputes losses' empirical tail summaries, validates path IDs and compares the paired estimates. The final section gives complete training and transfer commands. See the [study plan](../plans/{name[:3]}.md).''')
    code('''from pathlib import Path
import os, sys, json
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'extensions/scripts/review18.py').is_file())
sys.path[:0]=[str(root/'src'),str(root/'extensions/scripts')]
from IPython.display import display, SVG
import numpy as np
import pandas as pd
from review18 import review, read
from public18 import replay
import policies18 as p
folder=root/'extensions/evidence/18'
history, updates, freeze, results, costs, gaps=replay(folder)
env=read(folder/'transfer/environment.json')
training=read(folder/'selection/training.json')
print('Training jobs', len(training), 'checkpoints', len(history), 'updates', len(updates))
print('Development parameters and premium',p.inputs()[:2])
print('Transfer inputs', env)
print('Total measured training and validation job-seconds', round(history.query('paths==100000').seconds.sum(),2))
print('Original delta losses use the independent confirmation premium. Only extension outputs are written during reconstruction.')
display(pd.DataFrame(training)[['python','numpy','torch','platform','cpu']].drop_duplicates())''')
    md('''## 2 · Simulated trading account

Short one 30-day European call. Spot and strike start at 2,500 points. Each point is USD 100. Roll cash forward at 3% and credit a 1.5% continuous dividend yield using the beginning spot each day. For inventory change $d_j=a_j-a_{j-1}$ with initial shares zero and common premium as initial cash,

$$B_{j+1}= [B_j-S_jd_j-0.0001S_j|d_j|]e^{0.03/365}+a_jS_j(0.015/365).$$

At expiry sell the final holding, charge one more proportional fee and pay the positive part of spot minus strike. Loss in dollars is minus 100 times terminal cash. The independent stage 16 cash-flow ledger verifies the rollout to USD 0.000001.

The state contains log spot over strike, remaining fraction, last log return, trailing five-return RMS with zero padding, previous shares, cash divided by spot and fee in basis points. Only the first training block sets location and scale for the first four inputs. Variance is hidden. The three original deltas see projected instantaneous variance and therefore have an information advantage.

'''+theory)
    md('''## 3 · Training and validation

Use the development calibration of 4 January 2010. The daily spot process uses full truncation for variance coefficients and preserves the underlying Euler variance. Stream keys use 271012, 18, role and index. Ten independent blocks of 10,000 paths use role 0. A separate 10,000-path validation block uses role 1. Initialisation uses role 2 and RL exploration uses role 3. A common training pass has 400 Adam updates of 250 episodes. Cap gradient norm at 5. Use learning rates 0.003 for network weights and 0.012 for the learned threshold.

For scaled terminal dollar loss $L=\\mathrm{loss}/10000$, minimise $z+20(L-z)_+$ in expectation starting at $z=1$, or use squared loss as an ablation. Report unscaled dollars thereafter. Each of two sizes has three seeds. Choose the size with lowest mean final validation ES95, retaining all seeds. A flagged checkpoint has more than half its positions above 0.99 in absolute value. All finite runs count.''')
    code("methods="+repr(['rl_es','rl_mse','lstm_es','lstm_mse'] if rl else ['lstm_es','lstm_mse','ff_es'])+'''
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
    print(f'{method} had {ratio:.1%} of selected runs’ updates clipped.')''')
    md('''## 4 · Transfer to the existing 1 February 2023 calibration

The transfer script regenerated the three saved streams, 10,000 draws each, from seeds 371005 through 371007. Retain the recorded common premium and all delta failures. The complete-case comparison uses 29,603 paths. The all-available table shows how excluding 397 paths changes the apparent results. Values for trained policies are averages of separate seed-specific estimates. No ensemble trades are formed. Turnover measures traded dollar notional including liquidation. Raw turnover evaluates pre-squash targets and is diagnostic only. Timings for deltas exclude their original pricing costs.''')
    code('''include=methods+['scalar','guarded','MLP','unhedged','half']
base=results[results.method.isin(include)]
cols=['n','mean_loss','es95','es99','fees','turnover','raw_turnover','saturation']
display(base.groupby(['coverage','method'])[cols].mean().round(3))
display(base[base.coverage=='common'][['method','seed']+cols].round(3))''')
    md('''## 5 · Paired uncertainty

Each of 2,000 draws resamples matched paths within each stream. Re-rank losses for each method and seed and allocate fractional tail mass at the boundary. The contrast is the mean of three matched differences in ES95. A negative difference favours the policy on the left. Intervals condition on the calibrated model and fitted weights. Large seed dispersion or frequent gradient clipping warrants caution even when the simulation interval is narrow. The SD across three seed contrasts measures training instability separately. Pointwise percentile intervals are exploratory and unadjusted for multiplicity.''')
    code('''comparisons=gaps[gaps.policy.isin(methods)&gaps.reference.isin(include)]
display(comparisons.round(3))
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
display(forest(comparisons))''')
    code("primary="+repr(('rl_es','lstm_es') if rl else ('lstm_es','ff_es'))+'''
r=comparisons[(comparisons.policy==primary[0])&(comparisons.reference==primary[1])].iloc[0]
direction='lower' if r.gap<0 else 'higher' if r.gap>0 else 'unchanged'
print(f'{r.policy} versus {r.reference} on {r.n:,} common paths, ES95 is {direction} by USD {abs(r.gap):,.2f}.')
print(f'Paired interval [{r.low:,.2f}, {r.high:,.2f}]. Training-seed SD USD {r.seed_sd:,.2f}.')
print('The interval spans zero.' if r.low<=0<=r.high else 'The pointwise interval excludes zero.')''')
    md('''The reward-trained ES policy had higher transfer ES than the differentiable LSTM here. Nearly three fifths of updates in its selected runs reached the clipping threshold. The difference could reflect optimisation noise, stochastic training versus deterministic deployment, or the changed calibration. This experiment cannot isolate those mechanisms. The squared-loss ablation also achieved lower ES than its ES-trained counterpart.''' if rl else
       '''The recurrent ES policy reduced matched tail losses relative to the feedforward control and all three original deltas in this scenario. Its squared-loss ablation did even better on transfer ES. A training objective targeted at one tail and calibration need not perform best after transfer. These outcomes leave the original MLP-versus-Heston evidence unchanged. They do not establish that lower ES implies a smaller mean loss.''')
    md('''## 6 · Execution sensitivities

Zero and five basis points are unseen fee inputs. Compare adaptive decisions with reaccounting the original holdings under the same fee (fixed). For latency, execute yesterday's target today and observe the actual pretrade account. Start flat and cancel the final unexecuted order. No tuning uses these outcomes.''')
    code('''stress=costs[(costs.coverage=='common')&costs.method.isin(include)]
display(stress.pivot_table(index='method',columns='scenario',values='es95',aggfunc='mean').round(2))''')
    md('''## 7 · Complete reconstruction

The default replay above requires no PyTorch. The public package contains the 15 final fitted policies, validation and optimisation logs and all path-level terminal losses. Set VERIFY_POLICIES to True below to regenerate 13.5 million actions with NumPy, check terminal losses and repeat all 2,000 matched draws without training. Full rebuilding creates its own temporary training archives. The original intermediate checkpoints and transaction-by-transaction ledgers are excluded from distribution. For training create a separate CPU environment with Python 3.12, NumPy 2.2.5, SciPy 1.15.2 and PyTorch 2.7.1. On Linux install torch from the official CPU wheel index. Set SPX_TRAIN_PYTHON to that interpreter's absolute path. Keep the notebook kernel on the parent requirements. The opt-in cell runs all 30 jobs for the shared comparison, selects on validation and performs the transfer to a fresh location. The same files support both notebooks. Jobs are independent before selection. Hardware and linear algebra may change last digits and elapsed times.

Do not use results to choose a new policy on these paths. Estimates reflect simulation variation within one parameter vector and one risk-neutral environment. No conclusion about long-run hedging quality, market frictions beyond this model, or unseen equity-index regimes follows from this design.''')
    code('''VERIFY_POLICIES=False
if VERIFY_POLICIES:
    replay(folder,full=True)
REBUILD=False
if REBUILD:
    import subprocess
    dest=folder.parent/'18_reconstruction'
    dest.mkdir(exist_ok=False)
    env_run=dict(os.environ,PYTHONPATH=str(root/'src'),OPENBLAS_NUM_THREADS='1',
                 OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    def run(exe,program,*args):
        subprocess.run([exe,root/'extensions'/program,*args],cwd=root,env=env_run,check=True)
    train_python=os.environ['SPX_TRAIN_PYTHON']
    run(train_python,'tests/test_policies18.py')
    run(sys.executable,'tests/test_evaluate18.py')
    for job in range(30):
        run(train_python,'scripts/policies18.py','train','--job',str(job),'--out',dest/'jobs')
    run(sys.executable,'scripts/evaluate18.py','select','--jobs',dest/'jobs','--out',dest/'selection')
    run(sys.executable,'scripts/evaluate18.py','transfer','--jobs',dest/'jobs',
        '--selected',dest/'selection','--out',dest/'transfer')
    rebuilt=review(dest,full=True)
    display(rebuilt[-1])''')
    notebook=n.new_notebook(cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    for i,cell in enumerate(cells):
        cell.id=name+'_'+str(i)
    return name,notebook


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    opts=parser.parse_args()
    for rl in [False,True]:
        name,nb=build(rl)
        if opts.execute:
            NotebookClient(nb,timeout=600,resources={'metadata':{'path':str(ROOT)}}).execute()
        write(nb,EXT/'notebooks'/(name+'.ipynb'))
