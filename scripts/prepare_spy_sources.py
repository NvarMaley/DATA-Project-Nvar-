"""Stage authenticated SPY inputs for the optional chapter 19 upstream audits.

Use a local spy/ directory at mirror revision 37f6c456fe1a4775c875673fb8ef907d5cd2fd66
or the original ADA_SPY_2008_2025.zip. Optional --stocks and --rates accept
the named source file or its enclosing ADA ZIP. No downloads, label generation,
model fitting or updates to frozen evidence. OpenAI Codex assisted.
"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import duckdb

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'extensions/evidence/19'
SPY = 'ADA_SPY_2008_2025'
SAMPLE = 'ADA_data_figees'
RATES = 'ADA_data_complement_2026-12-07'
STOCK = 'stocks_sample_2022H2.zip'
CURVE = 'gsw_nominal_yield_curve.csv'
UNDERLYING = '847e60a441eb10969d87cd4a6da604257b782d9076168f68d5730b84096c79db'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_copy(src, dst, expected, name):
    digest = hashlib.sha256()
    while block := src.read(1024 ** 2):
        digest.update(block)
        dst.write(block)
    require(digest.hexdigest() == expected, 'Source mismatch: ' + name)


def source(path, member, expected):
    """Read one named payload. Do not extract arbitrary archive paths."""
    if file_hash(path) == expected:
        return path.read_bytes()
    with ZipFile(path) as z:
        require(z.namelist().count(member) == 1, 'Missing or repeated member: ' + member)
        data = z.read(member)
    require(hashlib.sha256(data).hexdigest() == expected, 'Source mismatch: ' + member)
    return data


def stock_csv(path):
    header = 'date,open,high,low,close,adjusted_close,volume,dividend_amount,split_coefficient'
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    writer.writerow(header.split(','))
    with duckdb.connect(config={'threads': 1}) as con:
        writer.writerows(con.execute('SELECT ' + header + ' FROM read_parquet(?) ORDER BY date',
                                     [str(path)]).fetchall())
    return out.getvalue().encode()


def package(mirror, dest, frozen, checks):
    """Annual hashes are pinned. Row-count targets come from the published census."""
    years = {}
    with tempfile.TemporaryDirectory(dir=dest) as scratch, ZipFile(dest/(SPY+'.zip'), 'x') as z:
        underlying = Path(scratch)/'underlying_prices.parquet'
        with (ZipFile(mirror) if mirror.is_file() else nullcontext()) as original:
            for year in [None, *range(2008, 2026)]:
                name = underlying.name if year is None else f'options_{year}.parquet'
                member = SPY + '/raw/' + name
                expected = UNDERLYING if year is None else frozen[str(year)]
                if original is not None:
                    require(original.namelist().count(member) == 1, 'Missing or repeated ' + member)
                with (original.open(member) if original else (mirror/name).open('rb')) as src:
                    with (underlying.open('xb') if year is None else z.open(member, 'w')) as target:
                        checked_copy(src, target, expected, name)
                if year is None:
                    z.write(underlying, member)
                else:
                    row = checks[year]
                    years[str(year)] = dict(file=name, sha256=expected, rows=int(row['rows']),
                        valid_bid_ask_strike_and_expiry=int(float(row['basic'])))
        data = stock_csv(underlying)
        require(hashlib.sha256(data).hexdigest() == frozen['stock'], 'Underlying CSV mismatch')
        z.writestr(SPY+'/spy_underlying_daily.csv', data)
        z.writestr(SPY+'/integrity.json', json.dumps(dict(years=years), sort_keys=True))


def stage(mirror, dest, stocks=None, rates=None):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    receipt = json.loads((FROZEN/'audit/receipt.json').read_text())
    for name in ('clock.csv', 'checks.csv', 'dates.csv'):
        file = FROZEN/'audit'/name
        require(file_hash(file) == receipt['files'][name], 'Changed audit file: ' + name)
    with (FROZEN/'audit/checks.csv').open() as stream:
        checks = {int(r['year']): r for r in csv.DictReader(stream)}
    overlap = json.loads((FROZEN/'overlap_detail.json').read_text())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        output = Path(scratch)/'sources'
        output.mkdir()
        if rates:
            name = RATES + '/raw/' + CURVE
            with ZipFile(output/(RATES+'.zip'), 'x') as z:
                z.writestr(name, source(rates, name, receipt['sources']['curve']))
        if stocks:
            name = SAMPLE + '/raw/' + STOCK
            with ZipFile(output/(SAMPLE+'_2026-12-07.zip'), 'x') as z:
                z.writestr(name, source(stocks, name, overlap['stock_sha']))
                folder = ROOT/'evidence/04/source'
                manifest = json.loads((folder/'manifest.json').read_text())
                h = hashlib.sha256()
                with z.open(SAMPLE+'/raw/options_sample_2022H2.zip', 'w') as target:
                    for i, part in enumerate(manifest['parts']):
                        require(part['file'] == f'options_sample_2022H2.zip.{i:02d}', 'Part order')
                        block = (folder/part['file']).read_bytes()
                        require(hashlib.sha256(block).hexdigest() == part['sha256'], 'Changed part')
                        h.update(block)
                        target.write(block)
                require(h.hexdigest() == overlap['quote_sha'], 'Provider option sample mismatch')
        package(mirror, output, receipt['sources'], checks)
        output.rename(dest)
    print('Verified annual data and underlying CSV. Frozen clock retained.')
    print('spy19.py audit ready:', bool(rates), 'overlap19.py audit ready:', bool(stocks))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mirror', type=Path, required=True, help='Local spy/ directory or original SPY ZIP')
    cli.add_argument('--stocks', type=Path, help=STOCK + ' or the ADA_data_figees provider ZIP')
    cli.add_argument('--rates', type=Path, help=CURVE + ' or the ADA_data_complement ZIP')
    cli.add_argument('--out', type=Path, required=True, help='New output directory')
    args = cli.parse_args()
    stage(args.mirror, args.out, args.stocks, args.rates)
