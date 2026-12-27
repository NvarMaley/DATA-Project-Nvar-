"""Shared notebook input and SVG helpers. OpenAI Codex assisted."""

from html import escape

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from IPython.display import SVG, display


def read_table(folder, name):
    """Read archived decimal values with round-trip precision."""
    return pd.read_csv(folder / (name + '.csv'), float_precision='round_trip')


ink, muted, rule = '#152F46', '#486277', '#D5E1E8'
teal, blue, rust, gold = '#007A71', '#345EB0', '#BA452E', '#A76508'


class NumericalChart:
    """Wide plot with a subtitle and labelled marks."""

    def __init__(self, title, subtitle, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {height}" width="880" height="{height}" role="img">',
               f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
               f'<rect width="880" height="{height}" fill="#fff"/>',
               '<g font-family="Arial, sans-serif">']
        self.chart_text(22,31,title,ink,21,'start',700)
        self.chart_text(22,56,subtitle,muted,14)

    def chart_text(self, x,y,value,color=ink,size=14,anchor='start',weight=400):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(value))}</text>')

    def line(self, x,y,u,v,color=rule,width=1,dash='none'):
        self.parts.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def dot(self, x,y,color,r=5):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="white" stroke-width="1.25"/>')

    def rect(self, x,y,w,h,color):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="3"/>')

    def show_chart(self):
        display(SVG(''.join(self.parts)+'</g></svg>'))


class CompactChart:
    """Single-title plot for comparisons and diagnostics."""

    def __init__(self, title, height):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="870" height="{height}" viewBox="0 0 870 {height}">',
                f'<rect width="870" height="{height}" fill="#fff"/><g font-family="sans-serif" fill="#173449" font-size="13">',
                f'<text x="24" y="29" font-size="18" font-weight="bold">{escape(title)}</text>']

    def label(self, x,y,text,anchor='start'):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}">{escape(str(text))}</text>')

    def line(self, x,y,u,v,color='#c3d2da',width=1):
        self.parts.append(f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="{width}"/>')

    def show(self):
        display(SVG(''.join(self.parts)+'</g></svg>'))


def reversal_share(a, b):
    """Discordant pairs divided by all pairs, including tied pairs in the denominator."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError("Expected paired vectors of at least two observations")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite observations")

    def ties(values):
        counts = np.unique(values, return_counts=True)[1]
        return int(counts @ (counts - 1) // 2)

    total = len(a) * (len(a) - 1) // 2
    ta, tb = ties(a), ties(b)
    if total in (ta, tb):
        return 0.0
    both = ties(np.rec.fromarrays([a, b]))
    # Kendall tau-b gives concordant minus discordant after restoring its scale.
    difference = kendalltau(a, b).statistic * np.sqrt(float(total - ta) * (total - tb))
    comparable = total - ta - tb + both
    return round((comparable - difference) / 2) / total
