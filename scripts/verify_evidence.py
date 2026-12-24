"""Read the reviewed public preparation notebooks only. OpenAI Codex authored the evidence checks."""
from spxv2.stage import ROOT,digest
import nbformat
import json
import re


def validate(stage,entry):
    src = ROOT/'notebooks'/(stage+'.ipynb')
    public = ROOT/'executed'/src.name
    if entry['notebook'] != src.name or entry['source_sha256']!=digest(src) or entry['public_sha256']!=digest(public):
        raise ValueError('Changed file: '+stage)
    clean = nbformat.read(src,4)
    visible = nbformat.read(public,4)
    nbformat.validate(visible)
    if len(clean.cells)!=len(visible.cells) or visible.metadata['scientific_result'] is not False:
        raise ValueError('Publication type mismatch: '+stage)
    n=0
    text=[]
    for a,b in zip(clean.cells,visible.cells):
        if a.cell_type!=b.cell_type:
            raise ValueError('Different cell type: '+stage)
        if a.cell_type=='code':
            n+=1
            if a.source!=b.source or a.outputs or b.execution_count!=n:
                raise ValueError('Non-equivalent source or cell order: '+stage)
            for output in b.outputs:
                if output.output_type=='stream' and output.name=='stdout':
                    text.append(output.text)
                elif output.output_type=='execute_result' and set(output.data)=={'text/plain'}:
                    text.append(output.data['text/plain'])
                else:
                    raise ValueError('Unexpected output type: '+stage)
    if n!=entry['code_cells'] or not text or entry['scientific_result'] is not False:
        raise ValueError('Invalid code count or result label: '+stage)
    transcript='\n'.join(text)
    if re.search(r'/Users/|/home/|/private/|@|Traceback|(?i:token=|password=)',transcript):
        raise ValueError('Inspect public outputs: '+stage)
    if stage=='01_calendar' and not re.search(r'All\s+3522\s+3487\s+35\s+12\s+0\s+99.01%',transcript):
        raise ValueError('Expected real calendar reconciliation absent')
    if stage=='01_calendar':
        expected=json.loads((ROOT/'config/session_reference.json').read_text())
        for period,row in expected['periods'].items():
            values=[row[key] for key in ('scheduled','observed','missing','off_calendar','repeats')]
            if not re.search(r'^'+period+r'\s+'+r'\s+'.join(map(str,values))+r'\s',transcript,re.M):
                raise ValueError('Unverified period: '+period)
        if expected['union_hash'] not in transcript:
            raise ValueError('Missing exact date-set fingerprint')
    return n


if __name__=='__main__':
    entries=json.loads((ROOT/'executed/index.json').read_text())
    stages=json.loads((ROOT/'config/stages.json').read_text())
    if [item['notebook'] for item in entries]!=[stage+'.ipynb' for stage in stages]:
        raise ValueError('Rebuild the full register with scripts/share_run.py all')
    print('Stage count:',len(entries),'Executed cells:',sum(validate(stage,r) for stage,r in zip(stages,entries)))
