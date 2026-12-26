"""Rebuild nineteen development checkpoints in protocol order. OpenAI Codex assisted."""
import argparse
from pathlib import Path
from spxv2.stage import ROOT
from spxv2.synthetic_merge import reconcile
from spxv2.heston_scalar import ScalarCompiler
from spxv2.mlp_schedule import schedule

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    frames, receipts = reconcile(ROOT/'evidence', ScalarCompiler())
    rows, winner = schedule(frames['train'], frames['validation'], ROOT/'runs/refit11',
                            rehearsal=False, workers=args.workers, resume=args.resume)
    print('Completed trials', len(rows), 'selected validation ID', winner)
