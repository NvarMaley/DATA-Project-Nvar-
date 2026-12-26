"""Notebook generation and inline vector charts. OpenAI Codex assisted."""
from html import escape
import json,os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import nbformat as nb
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[2]


def chart(data,title,unit,reference=None):
    from IPython.display import SVG,display
    import numpy as np
    if not data:
        raise ValueError('Empty chart')
    x=np.array(list(data.values()),float)
    if not np.isfinite(x).all() or min(x)<0:
        raise ValueError('Nonnegative values required')
    height=86+27*len(x)
    scale=438/max(float(max(x)),reference or 0.,1e-15)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 {height}" width="780" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#fafaf8"/>',
        f'<text x="18" y="26" font-size="17" font-weight="bold" fill="#12354a">{escape(title)}</text>',
        f'<text x="18" y="45" font-size="12" fill="#506473">{escape(unit)}</text>']
    for i,(label,value) in enumerate(data.items()):
        y=58+i*27
        parts+=[f'<text x="18" y="{y+13}" font-size="13" fill="#12354a">{escape(str(label))}</text>',
            f'<rect x="214" y="{y}" width="{scale*value}" height="16" fill="#187770"/>',
            f'<text x="{222+scale*value}" y="{y+13}" font-size="13" fill="#12354a">{value:.5g}</text>']
    if reference is not None:
        xr=214+scale*reference
        parts.append(f'<path d="M{xr} 52 V{height-18}" stroke="#cc5c26" stroke-width="2" stroke-dasharray="4 3"/>')
    display(SVG(''.join(parts)+'</svg>'))


def build(name,cells,execute=True):
    book=nb.v4.new_notebook(metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
    book.cells=[(nb.v4.new_markdown_cell if kind=='m' else nb.v4.new_code_cell)(text.strip())
                for kind,text in cells]
    path=ROOT/'extensions/notebooks'/(name+'.ipynb')
    path.parent.mkdir(parents=True,exist_ok=True)
    if execute:
        with TemporaryDirectory() as tmp:
            kernel=Path(tmp)/'kernels'/'extensions-replay'
            kernel.mkdir(parents=True)
            (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-B','-m',
                'ipykernel_launcher','-f','{connection_file}'],display_name='Replay',language='python')))
            os.environ['JUPYTER_PATH']=tmp
            NotebookClient(book,timeout=900,kernel_name='extensions-replay').execute(cwd=str(path.parent))
    nb.validate(book)
    nb.write(book,path)
    print(path.name,'code cells',sum(c.cell_type=='code' for c in book.cells),'executed',execute)
