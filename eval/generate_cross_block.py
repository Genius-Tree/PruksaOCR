"""Supplemental digital Thai reports. All text and annotations come from the renderer."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont

from eval.prepare_cross_block import ROOT, REPORT, sha

SYNTH = ROOT / "synthetic"
MANIFEST = REPORT / "cross_block_synthetic.jsonl"
FONTS = ("THSarabunNew.ttf", "Sarabun-Regular.ttf", "IBMPlexSansThai-Regular.ttf")
TOPICS = (
    "บริการห้องสมุดชุมชน", "อบรมผู้ประกอบการ", "จัดการน้ำในฤดูแล้ง", "ดูแลพื้นที่ป่าต้นน้ำ",
    "ฝึกอาชีพผู้สูงอายุ", "ตรวจคุณภาพอากาศ", "คัดแยกวัสดุเหลือใช้", "ฟื้นฟูพื้นที่ชุ่มน้ำ",
    "พัฒนาแหล่งเรียนรู้", "ส่งเสริมเกษตรอินทรีย์", "ซ่อมบำรุงทางเดินเท้า", "สนับสนุนโรงเรียนขนาดเล็ก")
LABELS = ("ร้อยละ", "สำเร็จแล้ว", "จำนวนทั้งหมด", "รอดำเนินการ")


def render(font_path, n):
    style, idx = divmod(n, 4)
    doc = f"synth{style+1}"
    key = f"{doc}_{idx+1}"
    rng = Random(18442+n)
    w, h = 1190, 1684
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    lines, parts, zones, grids = [], defaultdict(list), defaultdict(list), []
    accent = ("#0086c9", "#138479", "#525aa4")[style]

    def put(x, y, s, size=21, anchor="lm", color="#20242a"):
        font = ImageFont.truetype(str(font_path), round(size * (1.49, 1, .98)[style]))
        d.text((x, y), s, font=font, fill=color, anchor=anchor)

    def note(role, y, s, size=22):
        put(140, y, s, size)
        add(role, s)

    def add(role, s):
        lines.append(s)
        parts[role].append(s)

    def px(x):
        return round(x*1000/w)

    def py(y):
        return round(y*1000/h)

    def panel(top, panel_id):
        cols = (13, 10, 12, 14)[(idx+panel_id) % 4]
        pitch = 832 // cols
        row_height = (23, 27, 25, 24)[idx]
        left = (245, 211, 230)[style]
        right = left+pitch*cols
        rows = 3 + int(idx == 2)
        base, table = top+174, top+220
        bottom = table+rows*row_height
        totals = [rng.randint(820, 38530) for _ in range(cols)]
        done = [round(v*rng.uniform(.32, .98)) for v in totals]
        percentages = [round(100*x/y, 1) for x, y in zip(done, totals)]
        data = [[f"{p:.1f}" for p in percentages], [f"{a:,}" for a in done],
                [f"{a:,}" for a in totals], [f"{a-b:,}" for a, b in zip(totals, done)]]
        values = list(range(1, cols+1))
        note("body", top-38, f"ภาพที่ {idx+1}.{panel_id+1}    ผลการ{TOPICS[n]} ประจำไตรมาสที่ {panel_id+1}", 24)
        put(left-18, top+5, "ร้อยละ", 18, "rm")
        for tick in range(0, 101, 25):
            y = base-1.5*tick
            put(left-12, y, str(tick), 16, "rm")
            if style == 1 or not tick:
                d.line((left, y, right, y), fill="#aeb3b9", width=1)
        d.line((left, base-150, left, base), fill="#858585")
        for j, pct in enumerate(percentages):
            x = left+(j+.5)*pitch
            y = base-1.5*pct
            d.rectangle((x-pitch*.21, y, x+pitch*.21, base-1), fill=accent)
            put(x, y-12, f"{pct:.1f}", 16, "mm")
            put(x, base+23, str(values[j]), 17, "mm")
        put(left-10, base+23, "พื้นที่", 17, "rm")
        d.line((left, base-105, right, base-105), fill="#c95571", width=2)
        add("chart", "ร้อยละ\n100 75 50 25 0\n"+" ".join(data[0])+"\nพื้นที่ "+" ".join(map(str, values)))
        zones["chart"].append([0, py(top-11), 1000, py(table)])
        xs = [left+j*pitch for j in range(cols+1)]
        ys = [table+j*row_height for j in range(rows+1)]
        for x in xs:
            d.line((x, table, x, bottom), fill="#424242")
        for y in ys:
            d.line((left, y, right, y), fill="#424242")
        for j in range(rows):
            y = table+(j+.5)*row_height
            put(left-11, y, LABELS[j], 16, "rm")
            for c, value in enumerate(data[j]):
                put(left+(c+.5)*pitch, y, value, 16, "mm")
            add("table", LABELS[j]+" "+" ".join(data[j]))
        bounds = [0, py(table), 1000, py(bottom)]
        grids.append(dict(box=bounds, x=list(map(px, xs[:-1])), y=list(map(py, ys[:-1])), values=data[:rows]))
        zones["table"].append(bounds)
        note("body", bottom+35, f"ที่มา   ข้อมูลจำลองสำหรับทดสอบการอ่านตาราง จำนวน {cols} พื้นที่", 20)
        note("body", bottom+90, f"จำนวนงานที่สำเร็จแล้ว {sum(done):,} รายการ จากแผนทั้งหมด {sum(totals):,} รายการ")
        note("body", bottom+130, f"คิดเป็นร้อยละ {100*sum(done)/sum(totals):.2f} ของเป้าหมาย มีพื้นที่ที่ดำเนินงานได้ตามเกณฑ์ {sum(p>=70 for p in percentages)} แห่ง")

    note("header", 82, f"รายงานผลการ{TOPICS[n]} ปีงบประมาณ {2565+idx}", 26)
    zones["header"].append([0, 0, 1000, 73])
    panel(223, 0)
    note("body", 806, "ผลการติดตามความก้าวหน้าระหว่างปี", 25)
    note("body", 856, "สรุปผลจากหน่วยงานในแต่ละพื้นที่ ณ วันสิ้นไตรมาส แยกตามความคืบหน้าของงาน")
    panel(986, 1)
    d.line((140, 1560, 1060, 1560), fill=accent)
    note("footer", 1596, f"เอกสารจำลองเพื่อการทดสอบ     ชุดที่ {style+1}     หน้า {idx+1}", 19)
    zones["footer"].append([0, 927, 1000, 1000])
    buf = BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    (SYNTH / (key+".img")).write_bytes(data)
    return dict(key=key, document=doc, id="test_"+key, group="synthetic", sha=sha(data), grids=grids,
                zones=zones, font=font_path.name, font_sha256=sha(font_path.read_bytes()),
                reference=dict(full="\n".join(lines), parts={k: "\n".join(v) for k, v in parts.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path.home()/"Library/Fonts")
    args = parser.parse_args()
    SYNTH.mkdir(parents=True, exist_ok=True)
    data = [render(args.fonts / FONTS[n//4], n) for n in range(len(TOPICS))]
    manifest = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in data)
    if MANIFEST.exists() and MANIFEST.read_text() != manifest:
        raise ValueError("Synthetic panels changed. Check the recorded fonts and Pillow version")
    MANIFEST.write_text(manifest)


if __name__ == "__main__":
    main()
