"""Tải giá ngày 2021-12 → 2025-12 cho mọi cổ phiếu HoSE/HNX/UPCoM từ API công khai của Vietcap (VCI).
Gọi thẳng API (cùng endpoint vnstock dùng) vì gói vnstock không còn trên PyPI."""
from __future__ import annotations
import json, os, random, time
from datetime import datetime
from pathlib import Path
import pandas as pd
import requests

SHARD = int(os.getenv('SHARD', '0'))
N_SHARDS = int(os.getenv('N_SHARDS', '6'))
PAUSE = float(os.getenv('REQUEST_PAUSE', '1.5'))
OUT = Path(os.getenv('OUT_DIR', 'data/top3_nam/shards')); OUT.mkdir(parents=True, exist_ok=True)
BASE = 'https://trading.vietcap.com.vn/api/'
EXCH = {'HSX': 'HOSE', 'HOSE': 'HOSE', 'HNX': 'HNX', 'UPCOM': 'UPCOM'}
S = requests.Session()
S.headers.update({'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131 Safari/537.36',
                  'Accept': 'application/json', 'Content-Type': 'application/json',
                  'Referer': 'https://trading.vietcap.com.vn/', 'Origin': 'https://trading.vietcap.com.vn'})
TO_DATE = os.getenv('TO_DATE', '2026-01-01')
TO = int(datetime.fromisoformat(TO_DATE).timestamp())
COUNT = len(pd.bdate_range(os.getenv('START', '2021-12-01'), TO_DATE)) + 5

time.sleep(random.uniform(0, 3))


def call(method, url, **kw):
    last = None
    for k in range(5):
        try:
            r = S.request(method, url, timeout=30, **kw)
            if r.status_code == 429:
                raise RuntimeError('429')
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep((20 if '429' in str(e) else 3) * (k + 1) + random.uniform(0, 2))
    raise RuntimeError(f'{type(last).__name__}:{last}')


lst = pd.DataFrame(call('GET', BASE + 'price/symbols/getAll'))
print('listing columns:', list(lst.columns), flush=True)
lst = pd.DataFrame({'symbol': lst['symbol'].astype(str).str.upper(), 'exchange': lst['board'].astype(str).str.upper().map(EXCH),
                    'type': lst.get('type', 'STOCK')})
lst = lst[lst.exchange.notna() & (lst['type'].astype(str).str.upper() == 'STOCK') & lst.symbol.str.fullmatch(r'[A-Z0-9]{3}')]
lst = lst.drop_duplicates('symbol').sort_values('symbol').reset_index(drop=True)
if SHARD == 0:
    lst[['symbol', 'exchange']].to_csv(OUT / 'listing.csv', index=False)
symbols = [s for i, s in enumerate(lst.symbol) if i % N_SHARDS == SHARD]
if SHARD == 0:
    symbols += ['VNINDEX', 'VN30']  # chỉ số tham chiếu
    try:
        ind = call('GET', 'https://iq.vietcap.com.vn/api/iq-insight-service/v2/company/search-bar?language=1')['data']
        pd.DataFrame([{'symbol': c.get('code'), 'ten': c.get('name'),
                       'nganh_c2': (c.get('icbLv2') or {}).get('name'), 'nganh_c3': (c.get('icbLv3') or {}).get('name')}
                      for c in ind]).to_csv(OUT / 'nganh.csv', index=False)
    except Exception as e:
        print('Không lấy được ngành:', e, flush=True)
print(f'shard {SHARD}: {len(symbols)}/{len(lst)} mã', flush=True)

frames, errors = [], []
for i, sym in enumerate(symbols, 1):
    t0 = time.monotonic()
    try:
        js = call('POST', BASE + 'chart/OHLCChart/gap-chart',
                  json={'timeFrame': 'ONE_DAY', 'symbols': [sym], 'to': TO, 'countBack': COUNT})
        d = js[0] if isinstance(js, list) and js else js
        if not d or not d.get('t'):
            raise RuntimeError('EMPTY')
        z = pd.DataFrame({'date': pd.to_datetime(pd.to_numeric(d['t']), unit='s', utc=True).tz_convert('Asia/Ho_Chi_Minh').tz_localize(None).normalize(),
                          'open': pd.to_numeric(d['o'], errors='coerce'), 'high': pd.to_numeric(d['h'], errors='coerce'),
                          'low': pd.to_numeric(d['l'], errors='coerce'),
                          'close': pd.to_numeric(d['c'], errors='coerce'), 'volume': pd.to_numeric(d['v'], errors='coerce')})
        z = z.dropna(subset=['close']).drop_duplicates('date').sort_values('date')
        z['symbol'] = sym
        frames.append(z)
    except Exception as e:
        errors.append({'symbol': sym, 'error': str(e)[:200]})
    print(f'{SHARD} {i}/{len(symbols)} {sym} ok={not errors or errors[-1]["symbol"] != sym}', flush=True)
    time.sleep(max(0, PAUSE - (time.monotonic() - t0)))

if frames:
    pd.concat(frames, ignore_index=True).to_csv(OUT / f'price_shard_{SHARD}.csv.gz', index=False, compression='gzip')
pd.DataFrame(errors, columns=['symbol', 'error']).to_csv(OUT / f'errors_shard_{SHARD}.csv', index=False)
(OUT / f'meta_shard_{SHARD}.json').write_text(json.dumps(
    {'shard': SHARD, 'target': len(symbols), 'ok': len(frames), 'errors': len(errors), 'source': 'Vietcap gap-chart API'}, indent=2))
if not frames:
    raise RuntimeError(f'shard {SHARD} không có dữ liệu')
