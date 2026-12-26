"""Prepare a separately approved G1 bundle. No calibration or scoring. Codex assisted.

Run ./python.sh scripts/prepare_reserved.py --release FILE --sha256 HASH
after the experiment is frozen. Every input must reside beside FILE.
"""
import argparse
from pathlib import Path
from spxv2.reserved_inputs import prepare


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True,help='G1 release JSON')
    parser.add_argument('--sha256',required=True,help='Independently recorded release SHA-256')
    args=parser.parse_args()
    print('Published verified input panels in',prepare(args.release,args.sha256))
