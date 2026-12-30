"""Build an offline, local review of the two reference orders for every new PDF page."""
import base64
import json

from eval.bench_cell_groups import ROOT, REPORT, INPUTS, MODES, base, grid, sha, validate

SCRIPT = """
const el = id => document.getElementById(id);
const titles = {baseline:"PruksaOCR เดิม", latest:"ตรึงหัวตาราง", grouped:"จับกลุ่มในช่อง"};
const pct = x => x.toFixed(2)+"%";
let active = "grouped";
el("page").replaceChildren(...pages.map(p=>new Option(p.key,p.key)));
el("group").setAttribute("aria-label","คำถอดอ้างอิง");
el("group").replaceChildren(new Option("อ้างอิงทีละช่อง","cells"),new Option("อ้างอิงตามบรรทัด PDF","pdf"));
function show(){
 const p = pages.find(x=>x.key===el("page").value);
 const ref = el("group").value, current = p.modes[active];
 el("modes").replaceChildren(...Object.entries(titles).map(([m,title])=>{
   const b = document.createElement("button");
   b.textContent=title+" · "+pct(p.modes[m][ref]);
   b.setAttribute("aria-pressed",m===active);
   b.onclick=()=>{active=m;show()}; return b;
 }));
 el("note").textContent = "เอกสารจริง "+pages.length+" หน้า · คะแนนบนปุ่มวัดเฉพาะตาราง · "+
   (ref==="cells"?"อ่านเนื้อหาให้จบทีละช่องก่อนเดินไปทางขวา":"อ่านแนวนอนทีละบรรทัดตามชั้นข้อความ PDF");
 const stats = [["ทั้งหน้า",pct(p.full)],["ตาราง",pct(current[ref])],
    ["คู่ผิดลำดับ",current.wrong+" / "+p.pairs],["คู่ตัวเลขติดกัน",current.adjacent+" / "+p.numeric]];
 el("stats").replaceChildren(...stats.map(([label,num])=>{
    const box=document.createElement("div"),s=document.createElement("strong");
    s.textContent=num;box.append(s,label);return box;
 }));
 el("hint").textContent = "หัวตาราง "+p.headers.length+" กรอบ (สีฟ้า) · ย้าย "+p.moved.length+
   " ตำแหน่ง · ตรงช่องอ้างอิง "+p.exact+"/"+p.groups.length+" กลุ่ม"+
   (p.bad.length?" · สีชมพูคือกลุ่มที่คร่อมแถวย่อย":"");
 el("ref").textContent=p.ref[ref];
 el("scan").src="data:image/png;base64,"+p.image;
 const focus=el("focus");
 focus.hidden=true;
 el("tokens").replaceChildren(...current.order.map((id,i)=>{
   const b=document.createElement("button"),n=document.createElement("small");
   const group=active==="grouped" && p.groups.find(v=>v.includes(id));
   n.textContent=i+1;b.append(n,p.text[id]);
   b.title="ID "+id+(group?" · กลุ่ม "+group.join(", "):"");
   if(p.headers.includes(id))b.classList.add("heading");
   if(p.moved.includes(id))b.classList.add("changed");
   if(group && p.bad.includes(id))b.style.background="#ffcbd0";
   b.onclick=()=>{
     const ids=group||[id], boxes=ids.map(j=>p.boxes[j]);
     const extent=(which,fn)=>fn(...boxes.map(a=>a[which]));
     const x=extent(0,Math.min), y=extent(1,Math.min);
     focus.hidden=false;
     Object.assign(focus.style,{left:x*100/p.w+"%",top:y*100/p.h+"%",
       width:(extent(2,Math.max)-x)*100/p.w+"%",height:(extent(3,Math.max)-y)*100/p.h+"%"});
     Array.from(el("tokens").children).forEach((node,j)=>node.classList.toggle("active",ids.includes(current.order[j])));
   };
   return b;
 }));
 el("tokens").scrollTop=0;
}
el("page").onchange=show;
el("group").onchange=show;
show();
</script></html>
"""


def main():
    rows, refs = validate()
    pages = grid.load(rows, "baseline", ROOT, plan=INPUTS)
    records = base.read(REPORT/"cell_groups_pages.jsonl")
    data = []
    for row, s in zip(rows, records, strict=True):
        k = row["key"]
        page = pages[k]
        if k != s["key"] or sha(page["markdown"].encode()) != s["cells"]["grouped"]["markdown_sha256"]:
            raise ValueError("Stale score")
        ids = {i for i, role in enumerate(base.ground_truth(row, page)) if role == "table"}
        audit = s["audit"]
        modes = {m: dict(order=[i for i in s["orders"][m] if i in ids],
                         wrong=sum(g["inversions"][m] for g in audit["grids"]),
                         adjacent=audit["numeric_contiguous"][m],
                         **{ref: s[ref][m]["roles"]["table"]["routed"]["accuracy_pct"]
                            for ref in ("cells", "pdf")}) for m in MODES}
        groups = [c["line_ids"] for t in audit["tables"] for c in t["cells"] if len(c["line_ids"])>1]
        data.append(dict(key=k, w=page["width"], h=page["height"], modes=modes,
                         full=s["cells"]["baseline"]["full"]["accuracy_pct"],
                         ref=dict(pdf=refs[k]["parts"]["table"], cells=row["cell_table"]),
                         headers=audit["headers"], moved=audit["moved"], groups=groups,
                         bad=[i for group in audit["mismatches"] for i in group],
                         exact=audit["exact"], numeric=audit["numeric"],
                         pairs=sum(g["pairs"] for g in audit["grids"]),
                         text=[l["text"] for l in page["lines"]], boxes=[l["bbox"] for l in page["lines"]],
                         image=base64.b64encode((ROOT/(k+".img")).read_bytes()).decode()))
    shell = (REPORT/"cross_block_viewer.html").read_text().split("<script>")[0]
    shell = shell.replace("ลำดับการอ่านตาราง", "จับกลุ่มกรอบในช่องตาราง")
    shell = shell[:shell.index('<select id="group"')] + '<select id="group"></select>\n' + shell[shell.index('<select id="page"'):]
    dest = ROOT/"review"/"index.html"
    dest.parent.mkdir(exist_ok=True, parents=True)
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    dest.write_text(shell + "<script>const pages=" + encoded + ";\n" + SCRIPT)
    print(dest)


if __name__ == "__main__":
    main()
