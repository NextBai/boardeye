import sys, csv
rdr = csv.DictReader(sys.stdin)
for row in rdr:
    v = row.get('val/mAP_50_95','')
    if v and float(v) > 0:
        ep = row['epoch']
        map50 = float(v)
        ema = float(row['val/ema_mAP_50_95'])
        map_50 = float(row['val/mAP_50'])
        print(f"ep{ep} mAP50_95={map50:.4f} EMA={ema:.4f} mAP50={map_50:.4f}")
