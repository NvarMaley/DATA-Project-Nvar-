"""Stage 00 estimands, directions and decision boundaries. OpenAI Codex assisted."""
import json
import math
from .stage import ROOT
from .comparison import holm

PAIRS = (('mlp','heston_optimized'),('mlp','heston_scalar'),
         ('heston_optimized','heston_scalar'))


def register():
    config=json.loads((ROOT/'config/comparisons.json').read_text())
    if (config['test_access'] is not False or config['reserved_frozen'] is not False
        or config['equivalence_claims'] is not False or config['equivalence_margin'] is not None):
        raise ValueError('Development register only. Review any freeze or margin separately.')
    if (config['primary']!='H4' or config['contrast']!=dict(zip(('candidate','reference'),PAIRS[0]))
        or config['alpha']!=.95 or config['fee_bps']!=1 or config['multiplier']!=100
        or config['trade_days']!=1 or config['horizon_days']!=30
        or config['replicates']!=2000 or config['block_days']!=[5,10,20]
        or config['simulated_measure']!='Q' or not config['common_premium']
        or config['methods']!=['heston_scalar','heston_optimized','mlp']):
        raise ValueError('Primary experiment drift')
    settings=json.loads((ROOT/'config/acceptance.json').read_text())
    benchmark=settings['benchmark']
    if (config['index']!='SPX' or config['loss']!='minus_terminal_net_pnl_usd'
        or config['position']!='one short ATM call' or config['scope_reduction'] is not False
        or config['roles']!=dict(control='heston_scalar',operational='heston_optimized',candidate='mlp')
        or config['market_metric']!='equal-session MAE'
        or config['adjustment']!='Holm within each H3 and H4 family'
        or benchmark['primary_batch_size']!=1024 or benchmark['warmup_repetitions']!=5
        or benchmark['timing_repetitions']!=20
        or benchmark['initial_price_mae_tolerance_index_points']!=1.
        or benchmark['initial_delta_mae_tolerance']!=.01
        or settings['bootstrap']['primary']!=5 or settings['bootstrap']['confidence']!=.95
        or settings['risk']['h_days']!=10 or settings['risk']['levels']!=[.95,.975,.99]):
        raise ValueError('Decision boundary drift')
    return [
        ('H1','Main unseen synthetic groups at S=2500','SPX points and delta',
         'Mean absolute price and delta errors vs numerical reference, resample whole surfaces','Joint target',
         'Smaller than 1 point and 0.01 delta','Both one-sided 95% upper bounds strictly below limits',
         'Target not demonstrated if either limit fails'),
        ('H2','Paired median end-to-end CPU ratio on 1024 heterogeneous prices including preprocessing','Time ratio',
         'Optimised time divided by MLP time','Performance',
         'Ratio above 1','Lower 95% bound above 1 after five warmups and twenty measured rotations',
         'No demonstrated acceleration on this workload'),
        ('H3','Paired 2023 same-day score quotes after fit-only calibration. Equal session weights. January and unverified periods descriptive','SPX points',
         'Three paired differences in MAE after separate refits','Secondary, Holm within H3',
         'Two-sided, no signed prior and no forecasting claim','Report signed gaps and 95% intervals. Holm at 5% on three tests',
         'Insufficient evidence of a difference. No equivalence claim'),
        ('H4','Short ATM 30-day call under Q, matched paths, daily, 1 bp','USD per contract',
         'MLP minus optimised ES95, change only the delta, keep premium fixed, include both controls','Primary, Holm within H4',
         'Positive means greater losses. Test both directions','Re-rank ES by engine with two-sided 95% intervals. Holm at 5% on three tests',
         'No statistically established ES difference. No proof of equivalence or trading profit'),
        ('H5','Matched ten-day losses with 16 coalitions per reference','USD per position',
         'MLP ES97.5 minus each numerical baseline','Descriptive attribution',
         'Signed contributions in either direction','Require separable switches, independent inner-noise control and exact attribution closure',
         'A zero total may hide offsetting effects. Invalid switches preclude attribution')]


def joint_accuracy(price_upper,delta_upper):
    if not all(math.isfinite(x) and x>=0 for x in [price_upper,delta_upper]):
        raise ValueError('Invalid absolute-error bound')
    return price_upper<1. and delta_upper<.01


def decisions(family, records):
    """Return one family at a time. Reject duplicate, missing and non-registered contrasts."""
    if family not in ('H3','H4'):
        raise ValueError('Only H3 and H4 have registered three-way tests')
    keyed={}
    for row in records:
        pair=(row['candidate'],row['reference'])
        if (row.get('evidence')!='invented' or row['family']!=family or pair not in PAIRS or pair in keyed
                or not math.isfinite(row['difference'])):
            raise ValueError('Mismatched family, contrast or estimate')
        keyed[pair]=row
    if len(keyed)!=3:
        raise ValueError('Missing registered comparison')
    adjusted=holm([keyed[p]['p_raw'] for p in PAIRS])
    return [dict(**keyed[p], adjusted_p=adj,
                 conclusion=('undetermined' if adj>.05 or keyed[p]['difference']==0
                             else 'higher' if keyed[p]['difference']>0 else 'lower'))
            for p,adj in zip(PAIRS,adjusted,strict=True)]
