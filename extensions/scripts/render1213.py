"""Inline vector charts for study notebooks. OpenAI Codex assisted."""
from html import escape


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
