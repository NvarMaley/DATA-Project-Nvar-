"""Reconcile stage 09 offline by default, with an explicit, resumable recalibration option. Codex assisted."""
import argparse
from spxv2.calibration_validation import reproduce

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild',action='store_true',help='Recalibrate both engines from the saved pretest panels')
    args = parser.parse_args()
    print(reproduce(rebuild=args.rebuild))
