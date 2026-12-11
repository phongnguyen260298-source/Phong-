"""Tải giá ngày 2021-12 → 2025-12 cho mọi cổ phiếu HoSE/HNX/UPCoM (vnstock, nguồn VCI, không cần API key)."""
from __future__ import annotations
import json, os, random, time
from pathlib import Path
import pandas as pd
from vnstock import Listing, Quote

SHARD = int(os.getenv('SHARD', '0'))
N_SHARDS = int(os.getenv('N_SHARDS', '6'))
PAUSE = float(os.getenv('REQUEST_PAUSE', '3.5'))  # ~17 request/phút/runner, dưới hạn mức khách 20/phút
START, END = '2021-12-01', '2025-12-31'
OUT = Path('data/top3_nam/shards'); OUT.mkdir(parents=True, exist_ok=True)
EXCH = {'HSX': 'HOSE', 'HOSE': 'HOSE', 'HNX': 'HNX', 'UPCOM': 'UPCOM'}

time.sleep(random.uniform(0, 3))


def get_listing() -> pd.DataFrame:
    for k in range(5):
        try:
            d = Listing(source='VCI').symbols_by_exchange()
            if d is not None and not d.empty:
                break
        except BaseException as e:
            print('listing retry', k, e, flush=True)
        time.sleep(10 * (k + 1))
    else:
        raise RuntimeError('Không lấy được danh sách mã')
    print('listing columns:', list(d.columns), flush=True)
    low = {c.lower(): c for c in d.columns}
    sym = low.get('symbol') or low.get('ticker')
    ex = low.get('exchange') or low.get('board') or low.get('comgroupcode')
    out = pd.DataFrame({'symbol': d[sym].astype(str).str.upper().str.strip(),
                        'exchange': d[ex].astype(str).str.upper().str.strip().map(EXCH)})
    if 'type' in low:
        out = out[d[low['type']].astype(str).str.upper().isin(['STOCK'])]
    out = out[out.exchange.notna() & out.symbol.str.fullmatch(r'[A-Z0-9]{3}')]
    return out.drop_duplicates('symbol').sort_values('symbol').reset_index(drop=True)


lst = get_listing()
if SHARD == 0:
    lst.to_csv(OUT / 'listing.csv', index=False)
symbols = [s for i, s in enumerate(lst.symbol) if i % N_SHARDS == SHARD]
print(f'shard {SHARD}: {len(symbols)}/{len(lst)} mã', flush=True)


def fetch_one(sym):
    last = None
    for k in range(5):
        t0 = time.monotonic()
        try:
            d = Quote(symbol=sym, source='VCI').history(start=START, end=END, interval='1D')
            if d is None or d.empty:
                return None, 'EMPTY'
            tc = next((c for c in ['time', 'date', 'trading_date'] if c in d.columns), None)
            if tc is None or 'close' not in d.columns:
                return None, f'SCHEMA:{list(d.columns)}'
            z = pd.DataFrame({'date': pd.to_datetime(d[tc], errors='coerce').dt.normalize(),
                              'close': pd.to_numeric(d['close'], errors='coerce'),
                              'volume': pd.to_numeric(d.get('volume'), errors='coerce')})
            z = z.dropna(subset=['date', 'close']).drop_duplicates('date').sort_values('date')
            z['symbol'] = sym
            return (z, None) if not z.empty else (None, 'EMPTY_AFTER_FILTER')
        except BaseException as e:
            last = e
            msg = str(e).lower()
            time.sleep((20 if any(w in msg for w in ('rate', 'limit', '429')) else 3) * (k + 1))
        finally:
            el = time.monotonic() - t0
            if el < PAUSE:
                time.sleep(PAUSE - el)
    return None, f'{type(last).__name__}:{last}'


frames, errors = [], []
for i, s in enumerate(symbols, 1):
    z, e = fetch_one(s)
    (frames.append(z) if z is not None else errors.append({'symbol': s, 'error': e}))
    print(f'{SHARD} {i}/{len(symbols)} {s} ok={z is not None}', flush=True)

if frames:
    pd.concat(frames, ignore_index=True).to_csv(OUT / f'price_shard_{SHARD}.csv.gz', index=False, compression='gzip')
pd.DataFrame(errors, columns=['symbol', 'error']).to_csv(OUT / f'errors_shard_{SHARD}.csv', index=False)
(OUT / f'meta_shard_{SHARD}.json').write_text(json.dumps(
    {'shard': SHARD, 'target': len(symbols), 'ok': len(frames), 'errors': len(errors), 'source': 'vnstock VCI'}, indent=2))
if not frames:
    raise RuntimeError(f'shard {SHARD} không có dữ liệu')
