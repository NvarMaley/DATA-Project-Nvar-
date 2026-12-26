"""Resume validation without modifying calibration results. OpenAI Codex assisted."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from spxv2.calibration_validation import collect_month

if __name__=='__main__':
    with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn')) as pool:
        months = [str(y)+f'{m:02d}' for y in range(2020,2023) for m in range(1,13)]
        for month,path in zip(months,pool.map(collect_month,months)):
            print(month,path.name[:12],flush=True)
