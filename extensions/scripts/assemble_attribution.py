"""Publish the attribution notebook with an isolated full rebuild path. OpenAI Codex assisted."""
from pathlib import Path
from build21 import CELLS
from render1213 import build


def assembled():
    cells=list(CELLS)
    cells[0]=('m',cells[0][1]+"""
### Rebuild from an independent search run

For saved replay leave both switches off. For a fully independent run first complete chapter 13 in `extensions/rebuild13`, including its merge and verification. To repeat just the attribution valuation using the saved search, run `./python.sh extensions/scripts/trace_archive.py 13 --restore-search` from a clean checkout instead. To audit all 120 original attribution blocks, endpoints and bootstrap tables without repricing, use `./python.sh extensions/scripts/trace_archive.py 21 --reconcile`. Recomputing the 120 attribution blocks requires all 2,268 chapter 13 jobs. The compact tables and saved panel support the default replay. Start a fresh kernel and set `REBUILD=True` below. To use another completed 13 run, point `search_folder` at that directory.

The workspace helper verifies the task and table digests, copies the rebuilt 13 results and code into a fresh directory under `runs`, and links the shared data, configuration and chapter 12 evidence. Use a local POSIX filesystem with symbolic and hard link support. Leave the original checkout untouched during the run. The gate reaggregates the traces and checks the numerical design before the first of 120 blocks can run. The same rebuilt parent receipt governs attribution and verification. All numerical outputs stay in the new workspace. Keep the printed directory and the original checkout to audit the run. When moving between machines, transfer the verified chapter 13 outputs unchanged and regenerate the workspace on the destination because the links are absolute.
""")
    head=cells[1][1]
    anchor="sys.path[:0]=[str(root/'src'),str(root/'extensions/scripts')]"
    if head.count(anchor)!=1 or head.count('REBUILD=False')!=1:
        raise ValueError('Review the first cell layout')
    head=head.replace('REBUILD=False\n','').replace(anchor,"""REBUILD=False
search_folder=root/'extensions/rebuild13'
if REBUILD:
    import runpy
    if any(k in sys.modules for k in ('spxv2','game21','gp_core','worker21','merge21','search13')):
        raise RuntimeError('Restart this kernel before changing the reconstruction mode')
    create=runpy.run_path(str(root/'extensions/scripts/rebuild_workspace.py'))['prepare']
    root=create(search_folder)
    print('Independent reconstruction directory',root)
"""+anchor)
    head=head.replace('g.isolate()',"""if not (w.ROOT==m.ROOT==root) or Path(g.__file__).resolve().parent!=root/'extensions/scripts':
    raise ValueError('Modules from different workspaces. Restart the kernel.')
g.isolate()""")
    cells[1]=('c',head)
    for i,(kind,code) in enumerate(cells):
        if kind=='c' and "folder=w.OUT" in code:
            cells[i]=(kind,code.replace("    def call(", "    print('Attribution output directory',folder)\n    def call("))
    return cells


if __name__=='__main__':
    receipt=Path(__file__).resolve().parents[1]/'evidence/21/result/complete.json'
    if not receipt.is_file():
        raise SystemExit('Wait for chapter 21 verification before publishing')
    build('21_shapley',assembled())
