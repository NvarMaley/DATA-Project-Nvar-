"""Build a student-facing development report. OpenAI Codex assisted."""
from pathlib import Path
import nbformat as nb

def build():
    m=nb.v4.new_markdown_cell
    c=nb.v4.new_code_cell
    book=nb.v4.new_notebook()
    book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
    book.cells=[m("""# 11 · Learning Heston prices and differentiating them

Does the model with the smallest validation price error also deliver a useful hedge ratio? We select by mean absolute price error on validation only. Delta error remains a diagnostic. The final economic comparison requires separate hedging paths.

Each call and put shares its Heston parameters with the other contracts on its surface. Splitting by surface prevents near-duplicate observations from entering the validation sample. The notebook uses synthetic development labels only. OpenAI Codex assisted with implementation and documentation."""),
c("""from pathlib import Path
import json, sys
import numpy as np
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'evidence/summary.json').is_file())
sys.path.insert(0,str(root/'src'))
from spxv2.synthetic_design import design
from spxv2.synthetic_queue import jobs, audit
from spxv2.stage import digest
from spxv2.mlp_review import evaluate
from spxv2.mlp_fit import prepare, reload_trial
from spxv2.mlp_design import gradient_checks
proof = json.loads((root/'evidence/summary.json').read_text())['proof']
folder = root/'evidence'/proof
inputs = design()
ledger = json.loads((folder/'ledger.json').read_text())
parts = {}
for split in ('train','validation'):
    data = []
    for job, receipt in zip(jobs(),ledger['batches'],strict=True):
        name, start, stop = job
        if name != split:
            continue
        path = folder/name/f'{start:05d}-{stop:05d}.npz'
        assert digest(path)==receipt['sha256']
        assert audit(path, job, proof, inputs[name])==receipt['valid_sides']
        with np.load(path,allow_pickle=False) as batch:
            data.append({k:batch[k] for k in ('X','group','pair','valid','price','delta')})
    parts[split] = dict({k:np.concatenate([row[k] for row in data]) for k in data[0]},split=split)
    print(split, 'valid sides', int(parts[split]['valid'].sum()))"""),
m("""## Model selection

The direct network estimates price divided by spot. The residual network learns the correction to Black–Scholes with initial volatility equal to the square root of initial variance. Both use a training-only scaler, a paired call and put design and the same development populations. We keep the earliest checkpoint minimising validation mean squared error within a trial. Across the ten screening trials the smallest validation MAE in index points wins, breaking ties by ID. The other nine trials document activation, seed and sample-size sensitivity."""),
c("""models = root/'evidence/mlp'
checks = json.loads((models/'checksums.json').read_text())
assert set(checks)=={f'{i:02d}.npz' for i in range(1,20)}
for name, expected in checks.items():
    assert digest(models/name)==expected
controls, rows, winner = evaluate(parts, models)
print('Validation only. Lower errors are better.')
print('ID   Family     Role               Best epoch   Price MAE    Delta MAE')
for row in rows:
    t = row['trial']
    print(f"{t.id:02d}   {t.kind:10} {t.use:18} {row['best_epoch']:>5}      {row['price_mae']:10.5f}   {row['delta_mae']:.6f}")
for name, row in controls.items():
    print(name, 'price MAE', round(row['price_mae'],5), 'delta MAE', round(row['delta_mae'],6))
print('Selected trial',winner)"""),
m("""## Fixed-strike delta

With log-moneyness x = log(K/S) the price is S times a normalised function f(x). Holding strike and all other state variables fixed gives delta = f − df/dx. For the residual model we add the analytical Black–Scholes delta. Central differences perturb spot alone. They check the network derivative, whereas the previous comparison measures agreement with Heston."""),
c("""sample = prepare(parts['train'],parts['validation'])[1]
predict = reload_trial(models/f'{winner:02d}.npz')
for result in gradient_checks(predict,sample['X'],sample['side']):
    print(result)"""),
m("""## Interpretation

We report both option sides on the same retained contracts. A lower price error does not guarantee lower hedging loss. The next experiments should hold scenarios and initial premiums fixed to isolate the delta effect. These validation estimates are affected by model selection and must remain separate from the reserved evaluation.""")]
    return book

if __name__=='__main__':
    nb.write(build(),Path('notebooks/11_mlp.ipynb'))
