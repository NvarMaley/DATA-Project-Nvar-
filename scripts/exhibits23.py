"""Regenerate paper figures from saved observations. No pricing or fitting.
The SVG and PDF backends use the same geometry. OpenAI Codex assisted.
"""
from html import escape
import csv
import json

import numpy as np
import pandas as pd
from spxv2.hedge_review import upper_mean, interval
from spxv2.stage import ROOT, digest

SOURCE = ROOT/'evidence'
DEST = SOURCE/'figures'
INK, TEXT, GRAY, RULE = '#132D43', '#36506A', '#53697B', '#D6DFE6'
BLUE, ORANGE, GREEN = '#065F9D', '#BB4A18', '#007763'
METHOD = ['scalar','guarded','mlp']


def rgb(color):
    return ' '.join(f'{int(color[i:i+2],16)/255:.4f}' for i in (1,3,5))


def width(s, size):
    # Helvetica widths for the centered and right-aligned numeric tick labels.
    return size*sum(.278 if c in '., ' else .333 if c in '-()' else
                    .5 if c == 'x' else .889 if c=='%' else .556 for c in s)


class Figure:
    """Small vector drawing vocabulary. Coordinates in points from the top left."""
    def __init__(self, number, label, title, subtitle, height=358):
        self.h = height
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}" '
                    f'viewBox="0 0 720 {height}" role="img"><title>{escape(title)}</title>'
                    f'<desc>{escape(subtitle)}</desc><rect width="100%" height="100%" fill="white"/>']
        self.pdf = ['1 1 1 rg 0 0 720 %d re f'%height]
        self.text(24,24,number+'   /   '+label,11,BLUE,True)
        self.text(24,53,title,22,INK,True)
        self.text(24,75,subtitle,13,TEXT)
        self.line(24,90,696,90,RULE)

    def text(self, x, y, s, size=12, color=TEXT, bold=False, align='start'):
        s = str(s)
        self.svg.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="Helvetica,Arial,sans-serif" '
                        f'font-size="{size}" font-weight="{700 if bold else 400}" '
                        f'text-anchor="{align}" fill="{color}">{escape(s)}</text>')
        x -= {'middle':.5,'end':1,'start':0}[align]*width(s,size)
        s = s.replace('(','\\(').replace(')','\\)')
        self.pdf.append(f'BT {rgb(color)} rg /F{2 if bold else 1} {size} Tf '
                        f'{x:.3f} {self.h-y:.3f} Td ({s}) Tj ET')

    def line(self, x, y, xx, yy, color=RULE, w=1):
        self.path([(x,y),(xx,yy)],color,w)

    def path(self, points, color, w=2):
        pairs = ' '.join(f'{x:.3f},{y:.3f}' for x,y in points)
        self.svg.append(f'<polyline points="{pairs}" stroke="{color}" stroke-width="{w}" fill="none"/>')
        pts = ' '.join(f'{x:.3f} {self.h-y:.3f} {"l" if i else "m"}' for i,(x,y) in enumerate(points))
        self.pdf.append(f'{rgb(color)} RG {w} w {pts} S')

    def point(self, x, y, color, square=False, radius=4):
        r = radius
        if square:
            self.svg.append(f'<rect x="{x-r:.3f}" y="{y-r:.3f}" width="{2*r}" height="{2*r}" fill="{color}"/>')
            self.pdf.append(f'{rgb(color)} rg {x-r:.3f} {self.h-y-r:.3f} {2*r} {2*r} re f')
        else:
            self.svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="{color}"/>')
            angles = np.linspace(0,2*np.pi,33)
            coords = zip(x+r*np.cos(angles),self.h-y+r*np.sin(angles))
            pts = ' '.join(f'{a:.3f} {b:.3f} {"l" if i else "m"}' for i,(a,b) in enumerate(coords))
            self.pdf.append(f'{rgb(color)} rg {pts} f')

    def key(self, x, y, label, color, square=False):
        self.point(x,y-4,color,square)
        self.text(x+11,y,label,12,INK,True)

    def footer(self, text):
        self.line(24,self.h-34,696,self.h-34)
        self.text(24,self.h-13,text,11,GRAY)

    def save(self, folder, name):
        (folder/(name+'.svg')).write_text('\n'.join(self.svg+['</svg>'])+'\n')
        content = '\n'.join(self.pdf).encode('ascii')
        objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
                   b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                   (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 720 {self.h}] '
                    '/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>').encode(),
                   b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
                   b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
                   f'<< /Length {len(content)} >>\nstream\n'.encode()+content+b'\nendstream']
        blob = bytearray(b'%PDF-1.4\n')
        offsets = []
        for i, obj in enumerate(objects,1):
            offsets.append(len(blob))
            blob.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
        start = len(blob)
        blob.extend(b'xref\n0 7\n0000000000 65535 f \n')
        for offset in offsets:
            blob.extend(f'{offset:010} 00000 n \n'.encode())
        blob.extend(f'trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n'.encode())
        (folder/(name+'.pdf')).write_bytes(blob)


def estimate(rows, stage, panel, metric, engine, count, value, low=None, high=None):
    rows.append([stage,panel,metric,engine,count,value,low,high])


def accuracy(folder, rows):
    errors = {}
    for split in ('test','stress'):
        report = json.loads((SOURCE/'14'/(split+'.json')).read_text())
        archive = SOURCE/'14'/(split+'.npz')
        if digest(archive) != report['sha256'] or report['pilot']:
            raise ValueError('Unverified evaluation')
        with np.load(archive, allow_pickle=False) as z:
            mask = (z['reason']=='')[:,None] & z['valid'].all(axis=1)
            if mask.sum() != report['matched'] or mask.size != report['sides']:
                raise ValueError('Incorrect comparison sample')
            for j, m in enumerate(METHOD):
                e = abs(z['prediction'][:,j]-z['reference'])[mask]
                for k, metric in enumerate(('price','delta')):
                    mae = e[:,k].mean()
                    np.testing.assert_allclose(mae,report['methods'][m][metric]['mae'],atol=1e-15)
                    estimate(rows,14,split,metric+'_MAE',m,len(e),mae)
                    estimate(rows,14,split,metric+'_P95',m,len(e),np.quantile(e[:,k],.95))
                if m == 'mlp':
                    errors[split] = e
    f = Figure('01','HELD-OUT SYNTHETIC OPTIONS','Price errors rise across the upper half under stress',
               'Absolute MLP errors against the numerical reference. Each curve runs from the median to percentile 99.',376)
    f.key(29,112,'Ordinary test   /   19,200 sides',BLUE)
    f.key(372,112,'Short-dated stress   /   2,048 sides',ORANGE,True)
    for k, (left,label,top) in enumerate(((61,'Price error in index points',20),(414,'Spot delta error',.05))):
        f.text(left,142,label,13,INK,True)
        px = lambda p: left+271*(p-.5)/.49
        py = lambda value: 282-125*value/top
        for t in np.linspace(0,top,5 if k==0 else 6):
            f.line(left,py(t),left+271,py(t))
            f.text(left-9,py(t)+4,f'{t:.0f}' if k==0 else f'{t:.2f}',11,GRAY,align='end')
        for p in (.5,.65,.8,.9,.99):
            f.text(px(p),301,round(p*100),11,GRAY,align='middle')
        for i, (split,color) in enumerate((('test',BLUE),('stress',ORANGE))):
            q = np.linspace(.5,.99,99)
            values = np.quantile(errors[split][:,k],q)
            f.path([(px(a),py(b)) for a,b in zip(q,values)],color,2.1)
            for p in (.5,.8,.9,.99):
                f.point(px(p),py(np.quantile(errors[split][:,k],p)),color,i,3)
        a,b = [errors[s][:,k].mean() for s in ('test','stress')]
        f.text(left,328,f'MAE    {a:.4f}  test      {b:.4f}  stress',12,INK,True)
    f.footer('The horizontal scale shows the error percentile. Stress cases are outside the ordinary training domain. No clipping applied.')
    f.save(folder,'01_accuracy')


def timing(folder, rows):
    record = json.loads((SOURCE/'time14.json').read_text())
    if not record['complete'] or record['pilot'] or len(record['blocks']) != 960:
        raise ValueError('Incomplete timing rotations')
    f = Figure('02','VALIDATION BENCHMARK','Batch composition changes the inference speedup',
               'Median paired CPU time ratio for price requests. A value of 10 means the solver takes ten times as long.',370)
    f.key(29,113,'Optimised Heston / MLP',BLUE)
    f.key(275,113,'Classical Heston / MLP',GREEN,True)
    f.text(24,142,'Sides',12,INK,True)
    for left,kind,title in ((103,'heterogeneous','Different option states'),(420,'homogeneous','One shared surface')):
        f.text(left,142,title,13,INK,True)
        px = lambda v:left+242*v/100
        for tick in [0,25,50,75,100]:
            f.line(px(tick),151,px(tick),305)
            f.text(px(tick),322,str(tick)+'x',11,GRAY,align='middle')
        for i,n in enumerate([1,64,1024,4096]):
            y = 171+i*39
            if left == 103:
                f.text(24,y+4,f'{n:,}',12,INK,True)
            block = [r for r in record['blocks'] if r['task']=='price' and r['size']==n and r['geometry']==kind]
            pair = pd.DataFrame(block).pivot(index='rotation',columns='method',values='cpu_ns')
            if pair.shape != (20,3) or pair.isna().any().any():
                raise ValueError('Unpaired timing')
            item, = [r for r in record['settings'] if r['task']=='price' and r['geometry']==kind and r['size']==n]
            if not item['complete_coverage']:
                raise ValueError('Incomplete timing coverage')
            for j,(method,color) in enumerate((('guarded',BLUE),('scalar',GREEN))):
                key = method+'_over_mlp'
                ratio = (pair[method]/pair['mlp']).median()
                np.testing.assert_allclose(ratio,item['cpu_ratios'][key]['median'])
                lo,hi = item['cpu_ratios'][key]['ci95']
                estimate(rows,14,kind+'_'+str(n),'CPU_ratio',key,20,ratio,lo,hi)
                yy = y+(-8 if not j else 8)
                f.line(px(lo),yy,px(hi),yy,color,2)
                f.point(px(ratio),yy,color,j,3.4)
                f.text(px(hi)+7,yy+3.5,f'{ratio:.1f}',10.5,color,True)
    f.footer('One Linux CPU thread. Five warmups and 20 rotations. Whiskers show paired 95% intervals. Training excluded.')
    f.save(folder,'02_timing')


def market(folder, rows):
    panel = pd.read_csv(SOURCE/'market15/sessions.csv')
    panel = panel.loc[(panel['sample']=='compatible') & (panel.matched>0)].copy()
    panel['year'] = panel.date.str[:4]
    if panel.duplicated(['panel','date']).any() or set(panel.year) != {'2020','2021','2022'}:
        raise ValueError('Market figure requires the validation sessions only')
    f = Figure('03','SPX VALIDATION   /   2020-2022','The network has larger market errors in each year',
               'Mean absolute deviation from the quoted midpoint in index points. Each matched session has equal weight.',421)
    f.key(30,113,'Classical and optimised Heston',BLUE)
    f.key(306,113,'MLP',ORANGE,True)
    f.text(594,113,'Matched sessions',12,TEXT,True)
    px = lambda v: 182+388*v/5
    for tick in range(6):
        f.line(px(tick),138,px(tick),357)
        f.text(px(tick),375,tick,11,GRAY,align='middle')
    for i, (kind,label) in enumerate((('fixed','Shared parameters'),('own','Separate refits'))):
        block = panel[panel.panel==kind]
        y = 137+i*120
        f.text(24,y,label,13,INK,True)
        for j, (year, group) in enumerate(block.groupby('year')):
            yy = y+25+30*j
            f.text(24,yy+4,year,12)
            f.text(645,yy+4,len(group),12,TEXT,align='middle')
            mae = [(group[m+'_abs']/group.matched).mean() for m in METHOD]
            for m, value in zip(METHOD, mae):
                estimate(rows,15,kind+'_'+year,'session_MAE',m,len(group),value)
            if round(mae[0],2) != round(mae[1],2):
                raise ValueError('Numerical markers cannot be combined')
            a,b = map(px,mae[1:])
            f.line(a,yy,b,yy,'#9AAFC0',2)
            f.point(a,yy,BLUE)
            f.text(a-10,yy+4,f'{mae[1]:.2f}',12,BLUE,True,'end')
            f.point(b,yy,ORANGE,True)
            f.text(b+10,yy+4,f'{mae[2]:.2f}',12,ORANGE,True)
    f.footer('Compatible sides only. Both Heston estimates coincide at two decimals. The two panels have different coverage.')
    f.save(folder,'03_market')


def risk(folder, rows):
    with np.load(SOURCE/'hedge16.npz', allow_pickle=False) as z:
        net = z['losses'][:,0,1]
        keep = np.isfinite(net).all(axis=0)
        hedges = net[:,keep]
        hedge_ci = interval(hedges[1:],z['seeds'][keep])
    with np.load(SOURCE/'risk17.npz', allow_pickle=False) as z:
        changes = (z['prices']-z['premium']*np.exp(.03*10/365))*100
    if changes.shape != (3,30000,3) or not np.isfinite(changes).all():
        raise ValueError('Incomplete portfolio panel')
    books = [changes[:,:,1],changes.sum(axis=2)]
    rng = np.random.default_rng(271010)
    draws = np.empty((2000,2))
    for i in range(2000):
        ids = rng.integers(0,30000,30000)
        for j, losses in enumerate(books):
            draws[i,j] = upper_mean(losses[2,ids],.975)-upper_mean(losses[1,ids],.975)
    bounds = [hedge_ci,*np.quantile(draws,[.025,.975],axis=0).T]
    f = Figure('04','DEVELOPMENT SIMULATION   /   ONE CALIBRATION','The tail-loss difference depends on the position',
               'MLP minus optimised Heston expected shortfall in USD. Negative values mean lower estimated tail losses.',373)
    f.text(24,119,'Position and horizon',12,INK,True)
    f.text(249,119,'Paired 95% interval',12,INK,True)
    f.text(555,119,'Gap and interval',12,INK,True)
    px = lambda v: 229+292*(v+350)/425
    for tick in (-300,-200,-100,0):
        f.line(px(tick),133,px(tick),288,INK if tick==0 else RULE,1.2 if tick==0 else 1)
        f.text(px(tick),304,tick,11,GRAY,align='middle')
    for i,(losses,title,sub,level) in enumerate(zip([hedges,*books],
            ['Daily hedge, 30 days','Static ATM call, 10 days','Static ladder, 10 days'],
            ['ES 95%    /    1 bp fee','ES 97.5%    /    1 call','ES 97.5%    /    3 calls'],(.95,.975,.975))):
        es = [upper_mean(row,level) for row in losses]
        lo,hi = bounds[i]
        gap = es[2]-es[1]
        for method, value in zip(METHOD,es):
            estimate(rows,16 if i==0 else 17,title,'ES_'+str(level),method,losses.shape[1],value)
        estimate(rows,16 if i==0 else 17,title,'ES_'+str(level),'mlp_minus_guarded',losses.shape[1],gap,lo,hi)
        y = 156+i*56
        color = BLUE if i==0 else GREEN
        f.text(24,y-2,title,13,INK,True)
        f.text(24,y+15,sub,11,GRAY)
        f.line(px(lo),y,px(hi),y,color,2)
        for endpoint in (lo,hi):
            f.line(px(endpoint),y-6,px(endpoint),y+6,color,1.5)
        f.point(px(gap),y,color,i!=0,4)
        f.text(555,y-2,f'{gap:+.2f}',14,color,True)
        f.text(555,y+15,f'[{lo:+.2f}, {hi:+.2f}]',11,GRAY)
    mean_gap = hedges[2].mean()-hedges[1].mean()
    estimate(rows,16,'Daily hedge, 30 days','mean_loss','mlp_minus_guarded',hedges.shape[1],mean_gap)
    f.text(24,328,f'Mean loss on the daily hedge rose by USD {mean_gap:.2f} despite the lower ES estimate.',13,INK,True)
    f.footer(f'Paired path bootstrap, 2,000 draws. The hedge uses {hedges.shape[1]:,} matched paths and the static books use 30,000.')
    f.save(folder,'04_tail')


def build(folder=DEST):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for draw in (accuracy,timing,market,risk):
        draw(folder,rows)
    with (folder/'estimates.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['stage','panel','metric','method','sample_size','estimate','low95','high95'])
        writer.writerows(rows)
    return rows


if __name__=='__main__':
    print('Estimates written',len(build()))
