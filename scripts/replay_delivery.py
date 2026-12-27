"""Run the saved-label and model notebooks using a clean kernel each. Codex assisted."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
output = root/'runs/replayed'
output.mkdir(exist_ok=True, parents=True)
with TemporaryDirectory() as temp:
    kernel = Path(temp)/'kernels'/'spx-replay'
    kernel.mkdir(parents=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(
        argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        display_name='SPX replay',language='python')))
    os.environ['JUPYTER_PATH']=temp
    for name in ('00_study','00_protocol','01_calendar','02_quotes','04_settlement','03_forward','05_iv','06_heston','07_pde','08_mc','09_calibration','10_synthetic','11_mlp','12_gp','13_search','14_validation','14_freeze','14_synthetic','15_market','15_evaluation','16_hedging','17_nested','17_confirmation','17_controls','17b_regimes','18a_lstm','18b_policy','18c_transfer','19_spy','20a_basket','20b_regimes','20b_mixture','21_shapley','21_modules','22_audit','23_exhibits','C04_sensitivity','ANN01_pinn','ANN02_regimes','25_reproduction'):
        path = root/'notebooks'/(name+'.ipynb')
        book = nbformat.read(path,4)
        for cell in book.cells:
            if cell.cell_type=='code':
                cell.outputs=[]
                cell.execution_count=None
        NotebookClient(book,timeout=600,kernel_name='spx-replay').execute(cwd=str(root))
        nbformat.write(book, output/path.name)
        print(name, 'executed successfully',flush=True)
