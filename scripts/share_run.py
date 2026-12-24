"""Derive a public, output-bearing Markdown and notebook record. OpenAI Codex assisted.

Only use reviewed preparation cells. No remote write occurs here.
"""
import json
import re
import argparse
import nbformat
from pathlib import Path
from spxv2.stage import ROOT, digest
from replay import replay, local_kernel
from spxv2.plan_check import verify


def publish(name):
    evidence = replay(name)
    source = ROOT/'notebooks'/(name+'.ipynb')
    local = ROOT/'runs'/'preparation'/name/evidence['receipt']
    original = nbformat.read(source,as_version=4)
    notebook = nbformat.read(local/'executed.ipynb',as_version=4)
    record = json.loads((local/'preparation.json').read_text())
    if record['scientific_result'] is not False or record['stage']!=name:
        raise ValueError('Unexpected evidence origin')
    if [c.source for c in notebook.cells] != [c.source for c in original.cells]:
        raise ValueError('Source mismatch')
    out = ROOT/'executed'
    out.mkdir(exist_ok=True)
    notebook.metadata = original.metadata.copy()
    notebook.metadata['source_sha256']=digest(source)
    notebook.metadata['release_kind']='executed preparation'
    for c in notebook.cells:
        if c.cell_type=='markdown':
            c.source=re.sub(r'\]\(([^/:# )]+[.]ipynb)\)',r'](../notebooks/\1)',c.source)
        if c.cell_type!='code':
            continue
        c.metadata={}
        for item in c.outputs:
            if item.output_type=='stream' and item.name=='stdout':
                body=item.text
            elif item.output_type=='execute_result' and set(item.data)=={'text/plain'}:
                body=item.data['text/plain']
            else:
                raise ValueError('Review unexpected rich or diagnostic output before sharing')
            if re.search(r'/Users/|/home/|/private/|(?:[A-Z]:\\\\)|@|(?i:token=|secret=|password=|raw_bid|raw_ask)',body):
                raise ValueError('Possible private text in '+name)
    nbformat.validate(notebook)
    dest=out/source.name
    nbformat.write(notebook,dest)
    return dict(notebook=dest.name,source_sha256=digest(source),public_sha256=digest(dest),
                code_cells=evidence['cells'],scientific_result=False)


if __name__=='__main__':
    plan=json.loads((ROOT/'config/stages.json').read_text())
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=list(plan))
    arg=parser.parse_args()
    verify()
    with local_kernel():
        meta=publish(arg.stage)
    print(json.dumps(meta,indent=2))
