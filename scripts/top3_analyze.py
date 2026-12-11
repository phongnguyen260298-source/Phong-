"""Lợi suất mua-và-giữ theo năm dương lịch 2022-2025, chọn top 3 mỗi năm."""
from pathlib import Path
import pandas as pd

P = Path('data/top3_nam'); SH = P / 'shards'
MIN_KL = 100_000  # khối lượng bình quân phiên trong năm

px = pd.concat([pd.read_csv(f, parse_dates=['date']) for f in sorted(SH.glob('price_shard_*.csv.gz'))], ignore_index=True)
lst = pd.read_csv(SH / 'listing.csv')
if px.close.median() > 500:  # API trả đồng → quy về nghìn đồng
    px['close'] = px.close / 1000
print('mã có giá:', px.symbol.nunique(), '/ danh sách:', len(lst))

rows = []
for sym, g in px.sort_values('date').groupby('symbol'):
    for y in (2022, 2023, 2024, 2025):
        prev, cur = g[g.date.dt.year == y - 1], g[g.date.dt.year == y]
        if prev.empty or cur.empty:
            continue
        p0, p1 = prev.iloc[-1], cur.iloc[-1]
        # Phải giao dịch sát 31/12 năm trước (mua được từ đầu năm) và sát 31/12 năm đó (bán được cuối năm)
        if p0.date < pd.Timestamp(y - 1, 12, 20) or p1.date < pd.Timestamp(y, 12, 20):
            continue
        rows.append({'nam': y, 'ma': sym, 'ngay_mua': p0.date.date(), 'gia_mua': p0.close,
                     'ngay_ban': p1.date.date(), 'gia_ban': p1.close,
                     'loi_suat_pct': round((p1.close / p0.close - 1) * 100, 2),
                     'kl_tb_phien': round(cur.volume.mean()),
                     'gtgd_tb_ty': round((cur.close * cur.volume).mean() * 1000 / 1e9, 2),
                     'so_phien': len(cur)})

r = pd.DataFrame(rows).merge(lst, left_on='ma', right_on='symbol', how='left').drop(columns='symbol')
r['dat_thanh_khoan'] = r.kl_tb_phien >= MIN_KL
r = r.sort_values(['nam', 'loi_suat_pct'], ascending=[True, False])
r.to_csv(P / 'loi_suat_tat_ca.csv', index=False)

liq = r[r.dat_thanh_khoan]
top_all = liq.groupby('nam').head(10).assign(pham_vi='3 san')
top_hose = liq[liq.exchange == 'HOSE'].groupby('nam').head(10).assign(pham_vi='HOSE')
pd.concat([top_all, top_hose]).to_csv(P / 'top10_moi_nam.csv', index=False)

print(pd.concat([top_all.groupby('nam').head(3), top_hose.groupby('nam').head(3)]).to_string())
# Kiểm tra chéo với báo chí: TNC 2022 ~+95% (giá điều chỉnh), VIX 2023 ~+200%, GEE 2025 ~+800%
print(r[r.ma.isin(['TNC', 'VIX', 'GEE']) & r.nam.isin([2022, 2023, 2025])][['nam', 'ma', 'gia_mua', 'gia_ban', 'loi_suat_pct']].to_string())
assert len(r) > 1000 and r.nam.nunique() == 4, 'thiếu dữ liệu'
