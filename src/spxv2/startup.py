"""Preparation contracts for the launch. OpenAI Codex drafted the inventory checks."""
import json
from hashlib import sha256
from spxv2.stage import ROOT


def protocol():
    """Check that the executable design agrees with the question. No vendor files."""
    fingerprints = {}
    def read(name):
        raw = (ROOT/'config'/(name+'.json')).read_bytes()
        fingerprints[name] = sha256(raw).hexdigest()
        return json.loads(raw)

    scope, decisions, settings = map(read,['scope','comparisons','acceptance'])
    plan, phases = map(read,['stages','phases'])
    months = {}
    for role, (lo,hi) in scope['periods'].items():
        for year in range(lo,hi+1):
            for m in range(1,13):
                key = f'{year}-{m:02d}'
                if key in months:
                    raise ValueError('Overlapping month')
                months[key] = role
    if (sorted(months)[0], sorted(months)[-1], len(months)) != ('2010-01','2023-12',168):
        raise ValueError('Incomplete calendar')
    if decisions['methods'] != scope['methods'] or len(set(scope['methods'])) != 3:
        raise ValueError('Unmatched engines')
    if decisions['test_access'] or scope['market_test_open'] or decisions['reserved_frozen']:
        raise ValueError('Preparation requires an unopened evaluation')
    if decisions['pilot']['deadline_as_launch_gate'] or decisions['scope_reduction']:
        raise ValueError('Unexpected scope change')
    if decisions['primary']!='H4' or decisions['alpha']!=.95 or not decisions['common_premium']:
        raise ValueError('Unexpected economic question')
    stage_names = list(plan)
    if not stage_names.index('04_settlement') < stage_names.index('03_forward') < stage_names.index('05_iv'):
        raise ValueError('Settlement must precede parity')
    if phases['seal'] in phases['before_freeze']:
        raise ValueError('Release gate is a separate decision')
    return {
        'months': {period:sum(role==period for role in months.values()) for period in scope['periods']},
        'first_month':min(months),'last_month':max(months),'methods':decisions['roles'],
        'primary':dict(endpoint=decisions['primary'],tail=round(1-decisions['alpha'],5),
                       fee_bp=decisions['fee_bps'],multiplier=decisions['multiplier'],
                       candidate=decisions['contrast']['candidate'],reference=decisions['contrast']['reference']),
        'initial_inputs':len(scope['sources'])+len(scope['local']),
        'stages':len(plan), 'protected_access':False,
        'bootstrap_replicates':settings['bootstrap']['replicates'],
        'settings_hash':sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest(),
        'config_digests':fingerprints
    }
