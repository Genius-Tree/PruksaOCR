"""Independent procedural layouts for a post-review diagnostic. Never pool with real scans."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont, features

from eval.bench_chart_tables import (ROOT, REPORT, base, compare, load, run, sha,
                                     settings, summarize)

FONT = Path("/System/Library/Fonts/Supplemental/SukhumvitSet.ttc")
TITLES = [
    "จำนวนผู้ใช้บริการห้องสมุด", "จำนวนรอบขนส่งสินค้า", "ปริมาณน้ำฝนในพื้นที่",
    "จำนวนคำร้องที่ดำเนินการแล้ว", "ยอดสั่งซื้อรายสัปดาห์", "จำนวนผู้โดยสารรถรับส่ง",
    "จำนวนรายการยืมหนังสือ", "จำนวนชั่วโมงการทำงาน", "การใช้ไฟฟ้าของอาคาร",
    "จำนวนสมาชิกที่สมัครใหม่", "ผลการให้บริการรายเดือน", "จำนวนสินค้าที่ตรวจรับ",
]
CASES = [(6,1),(8,1),(10,1),(12,1),(6,2),(8,2),(10,2),(12,2),(6,0),(8,0),(10,0),(12,0)]


def sample(index, count, rows):
    """0 rows means axis labels and bars only. 1/2 rows are embedded numeric series."""
    if not features.check("raqm"):
        raise RuntimeError("Requires Thai shaping")
    rng = random.Random(8107+index)
    width, height = 1500, 980
    im = Image.new("RGB", (width,height), "white")
    draw = ImageDraw.Draw(im)
    refs = {"body": [], "chart": [], "table": []}
    ink = "#142d43"
    color = ["#2966a1","#07856c","#9d4567","#6243a0"][index%4]
    rule = ["#a5b7c6","#78909e","#9aa5b4","#536572"][index%4]

    def put(x, y, text, size, role):
        font = ImageFont.truetype(str(FONT), size, index=3)
        draw.text((x,y), text, font=font, fill=ink, anchor="mm")
        refs[role].append(text)

    put(750,55,TITLES[index]+" ประจำปี 2568",44,"body")
    left, right, bottom = 205, 1435, 644
    step = (right-left)/count
    for tick in range(6):
        y = 144+100*tick
        draw.line((left,y,right,y), fill="#c7d3d8", width=2)
        put(left-45,y,str(500-100*tick),24,"chart")
    data = [[rng.randint(54,465) for _ in range(count)] for j in range(max(1,rows))]
    for i in range(count):
        for j, series in enumerate(data):
            x = left+step*(i+.5+(j-(len(data)-1)/2)*.32)
            half = step*(.14 if len(data)==2 else .24)
            draw.rectangle((x-half,bottom-series[i],x+half,bottom-2),fill=color if j==0 else "#e49839")
    if rows:
        head = 96 if index%2==0 else 74
        floor = bottom+head+rows*53
        for y in [bottom]+[bottom+head+53*i for i in range(rows+1)]:
            draw.line((left if y==bottom else 49,y,right,y),fill=rule,width=2)
        for i in range(count+1):
            x = round(left+i*step)
            draw.line((x,bottom,x,floor),fill=rule,width=2)
        draw.line((49,bottom+head,49,floor),fill=rule,width=2)
        for i in range(count):
            x = left+step*(i+.5)
            if index%2==0:
                put(x,bottom+21,"กลุ่มที่",22,"table")
                put(x,bottom+62,str(i+1),25,"table")
            else:
                put(x,bottom+34,"เขต "+str(i+1),24,"table")
        for j, series in enumerate(data):
            y = bottom+head+25+53*j
            put(125,y,"ปี "+str(2568-j),24,"table")
            for i,v in enumerate(series):
                put(left+(i+.5)*step,y,str(v),24,"table")
    else:
        for i in range(count):
            put(left+step*(i+.5),bottom+34,"เขต "+str(i+1),24,"chart")
    put(750,927,"ตัวอย่างข้อมูลจำลอง",23,"body")
    key = "probe"+str(index+1).zfill(2)
    path = ROOT/(key+".img")
    im.save(path,format="PNG")
    zones = dict(chart=[[0,110,1000,658 if rows else 790]])
    if rows:
        zones["table"] = [[0,658,1000,890]]
    row = dict(key=key, id=key, document=key, group="embedded" if rows else "axis",
               sha=sha(path.read_bytes()), zones=zones)
    full = " ".join(refs["body"][:1]+refs["chart"]+refs["table"]+refs["body"][1:])
    return row, dict(full=full,parts={k:" ".join(v) for k,v in refs.items() if v})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "run", "score"])
    args = ap.parse_args()
    plan = ROOT/"probe.json"
    if args.action == "prepare":
        values = [sample(i,n,r) for i,(n,r) in enumerate(CASES)]
        plan.write_text(json.dumps(values,ensure_ascii=False))
        print("Frozen",sha(plan.read_bytes()))
        return
    rows, refs = zip(*json.loads(plan.read_text()))
    for row in rows:
        if row["sha"] != sha((ROOT/(row["key"]+".img")).read_bytes()):
            raise ValueError("Changed synthetic input")
    modes = ("baseline", "latest", "regions", "refined")
    if args.action == "run":
        for m in modes:
            run(rows, m, 2)
        return
    pages = {m:load(rows, m) for m in modes}
    scores=[]
    for r, ref in zip(rows, refs):
        k = r["key"]
        record = dict(key=k, group=r["group"], omission=None)
        for m in modes:
            record[m] = base.evaluate(r,pages[m][k],ref["full"],ref["parts"])
        for m in ("regions","refined"):
            record[m+"_delta"] = compare(r,pages["latest"][k],pages[m][k])
        scores.append(record)
    results = dict(plan_sha256=sha(plan.read_bytes()),font_sha256=sha(FONT.read_bytes()),
                   versions={m:settings(m)[2] for m in modes},
                   overall={m:summarize(scores,m) for m in modes}, pages=[])
    for s in scores:
        results["pages"].append({k:s[k] for k in ("key","group","regions_delta","refined_delta")})
    (REPORT/"chart_tables_probe.json").write_text(json.dumps(results,indent=2)+"\n")
    for m,r in results["overall"].items():
        print(m,r["label_accuracy_pct"],r["routed"]["mean_accuracy_pct"],r["full"]["mean_accuracy_pct"])
    for r in results["pages"]:
        print(r["key"],r["refined_delta"]["mixed_table_lines"],r["refined_delta"]["changed_truth"])


if __name__=="__main__":
    main()
