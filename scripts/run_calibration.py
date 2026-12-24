"""Run the private, restartable pretest ledger. Launch through python.sh."""
from pathlib import Path
import argparse
import fcntl
import os
import subprocess
import sys
from spxv2.calibration_run import BASE,ENGINES,ROOT,run


def worker(engine,offset,stride,limit):
    BASE.mkdir(exist_ok=True,parents=True)
    with (BASE/(engine+'.'+str(offset)+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(engine,offset,stride,limit)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine',choices=ENGINES)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--detach',action='store_true')
    args = parser.parse_args()
    if args.detach:
        if args.engine or args.limit or args.offset:
            parser.error('Detach starts the complete fixed partition only')
        BASE.mkdir(exist_ok=True,parents=True)
        for engine in ENGINES:
            for offset in range(2):
                log = BASE/(engine+'.'+str(offset)+'.log')
                with log.open('ab') as output:
                    proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),
                        '--engine',engine,'--offset',str(offset)],cwd=ROOT,stdin=subprocess.DEVNULL,
                        stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
                    print(engine,offset,proc.pid)
    elif args.engine:
        os.nice(8)
        worker(args.engine,args.offset,2,args.limit)
    else:
        parser.error('Select --detach or --engine and --offset 0 or 1')
