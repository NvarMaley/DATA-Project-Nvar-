"""Check development assignments without pricing any contract. OpenAI Codex assisted."""
from collections import Counter
import hashlib
import json

from spxv2.synthetic_design import design, input_hash
from spxv2.synthetic_queue import jobs


def manifest(parts, assignments):
    limits = {'train': 44800, 'validation': 9600}
    cursor = dict.fromkeys(limits, 0)
    owners = set()
    batches = []
    for split, start, stop in assignments:
        if split not in limits or start != cursor[split] or not start < stop <= limits[split]:
            raise ValueError('Unexpected split, overlap or gap')
        if start % 16 or stop % 16:
            raise ValueError('Incomplete surface')
        chunk = {key: value[start:stop] for key, value in parts[split].items()}
        groups = Counter(map(int, chunk['group']))
        if set(groups.values()) != {16} or owners.intersection(groups):
            raise ValueError('Repeated or fragmented parameter group')
        owners.update(groups)
        batches.append(dict(split=split, start=start, stop=stop, sha256=input_hash(chunk)))
        cursor[split] = stop
    if cursor != limits or len(owners) != 3400:
        raise ValueError('Incomplete development schedule')
    return dict(pairs=cursor, groups=len(owners), batches=batches)


if __name__ == '__main__':
    plan = manifest(design(), jobs())
    content = json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()
    print('Development input SHA-256', hashlib.sha256(content).hexdigest())
    print(len(plan['batches']), 'batches,', plan['groups'], 'surfaces,', plan['pairs'])
