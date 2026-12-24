"""Workload planning only. OpenAI Codex helped implement the resource arithmetic."""
from pathlib import Path
import os
import shutil
import json

ROOT=Path(__file__).resolve().parents[1]


def workload():
    settings=json.loads((ROOT/'config/acceptance.json').read_text())
    decision=json.loads((ROOT/'config/comparisons.json').read_text())
    risk=settings['risk']
    calibration=settings['calibration']
    paths=risk['outer']*max(risk['inner'])
    return {
        'visible_cpus':os.cpu_count(),
        'free_GiB':round(shutil.disk_usage(ROOT).free/2**30,2),
        'dense_31x2_float64_GiB':round(paths*31*2*8/2**30,2),
        'surface_call_ceiling':3487*len(decision['methods'])*len(calibration['start_vectors'])*calibration['max_calls_per_start'],
        'inner_paths_per_position':paths,
        'streaming_required':decision['pilot']['streaming'],
        'study_reduction':decision['scope_reduction'],
        'elapsed_time_is_measured':decision['pilot']['elapsed_time_in_costs'],
        'time_limit_as_launch_condition':decision['pilot']['deadline_as_launch_gate'],
        'test_access':decision['test_access'],
        'scientific_result':False,
    }


if __name__=='__main__':
    print(json.dumps(workload(),indent=2))
