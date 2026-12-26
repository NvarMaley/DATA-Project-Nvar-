"""Fresh CPU-only public review. OpenAI Codex assisted."""
from pathlib import Path
import sys
import json
import nbformat
from nbclient import NotebookClient
from replay import local_kernel
from spxv2.stage import ROOT,digest


def execute(stage):
    path=ROOT/'review'/(stage+'.ipynb')
    if path.parent.resolve()!=ROOT/'review' or not path.exists():
        raise ValueError('Unknown review')
    doc=nbformat.read(path,as_version=4)
    nbformat.validate(doc)
    code=[c for c in doc.cells if c.cell_type=='code']
    if not code or any(c.outputs or c.execution_count is not None for c in code):
        raise ValueError('Review inputs must be clean')
    before=digest(path)
    with local_kernel():
        NotebookClient(doc,kernel_name='spx-preparation',allow_errors=False,timeout=120).execute(cwd=str(path.parent))
    if digest(path)!=before or [c.execution_count for c in code]!=list(range(1,len(code)+1)):
        raise RuntimeError('Order or source drift')
    for cell in code:
        for item in cell.outputs:
            if item.output_type!='stream' or item.name!='stdout':
                raise ValueError('Unexpected review output')
            print(item.text,end='')
    result=ROOT/'runs'/'review'/stage
    result.mkdir(parents=True,exist_ok=True)
    nbformat.write(doc,result/'review.ipynb')
    print('Fresh code cells:',len(code),' Source digest:',before)


if __name__=='__main__':
    execute(sys.argv[1])
