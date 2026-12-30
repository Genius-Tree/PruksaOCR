"""Data rows use only their own slots, even between frozen headings and notes."""
from copy import deepcopy
import json
from random import Random

import cv2
import numpy as np
import pytest

from tools.thai_cross_block_order import cross_block_order
from tools.thai_header_rows import header_row_order, main


def sample():
    gray = np.full((385, 580), 255, dtype=np.uint8)
    for y in (50,130,170,210,250,290):
        gray[y:y+2,40:542] = 30
    for x in (40,140,240,340,440,540):
        gray[90 if x in (240,440) else 50:292,x:x+2] = 30
    gray[90:92,140:542] = 30
    lines = []
    def add(x,y,text,width=70):
        lines.append(dict(text=text,bbox=[x,y,x+width,y+24]))
    add(155,58,"ปี ๒๕๖๖",150)
    add(355,58,"ปี ๒๕๖๗",150)
    add(55,82,"พื้นที่")
    for x,t in zip([155,255,355,455],["จำนวน","ร้อยละ","จำนวน","ร้อยละ"],strict=True):
        add(x,98,t)
    for j,name in enumerate(("เกื้อกูล","นครปฐม","น้ำหนึ่ง","ปทุมธานี")):
        for col,value in enumerate((name,"๑๒.๕","๙๙","๑๒.๕","–" if j==1 else "44")):
            add(55+100*col,138+40*j,value)
    add(90,318,"ที่มา โรงเรียนศรีสุข",272)
    # Cell IDs 7..26 are split down the middle. A source note and part
    # of the heading occur in the middle of the original stream.
    left = [i for i in range(7,27) if (i-7)%5<2]
    right = [i for i in range(7,27) if i not in left]
    regions = [dict(kind="table",basis="layout:table",bbox=[40,50,542,292],line_ids=list(range(27))),
               dict(kind="body",basis="block",bbox=[60,310,400,350],line_ids=[27])]
    blocks = [dict(line_ids=[2,0,1,3,4,*left,27]),dict(line_ids=[5,6,*right])]
    return dict(lines=lines,regions=regions,blocks=blocks,height=385,width=580,
                markdown="\n".join(l["text"] for l in lines)), gray


def test_mixed_header_and_note_slots_kept_exactly():
    page,gray = sample()
    original = deepcopy(page)
    old = cross_block_order(page,gray)
    result = header_row_order(page,gray)
    assert page == original
    assert old["tables"] == []
    assert result["line_order"] == [2,0,1,3,4,*range(7,15),27,5,6,*range(15,27)]
    table, = result["tables"]
    assert table["header_ids"] == [2,0,1,3,4,5,6]
    assert [c["line_ids"][0] for c in table["cells"]] == list(range(7,27))
    assert all((c["row"],c["column"])==divmod(n,5) for n,c in enumerate(table["cells"]))
    assert header_row_order(page,gray)==result
    assert sorted(result["line_order"])==list(range(28))


def test_randomized_partitions_and_header_positions():
    rng = Random(1435)
    page,gray = sample()
    for _ in range(30):
        ids = list(range(28))
        rng.shuffle(ids)
        page["blocks"] = [dict(line_ids=ids[i:i+5]) for i in range(0,28,5)]
        result = header_row_order(page,gray)["line_order"]
        assert all(x==y for x,y in zip(ids,result,strict=True) if x<7 or x==27)
        assert [i for i in result if 7<=i<27]==list(range(7,27))


def test_missing_value_keeps_gap_and_all_surviving_ids():
    page,gray=sample()
    page["regions"][0]["line_ids"].remove(11)
    page["regions"][1]["line_ids"].append(11)
    view=header_row_order(page,gray)
    table,=view["tables"]
    assert (0,4) not in {(c["row"],c["column"])for c in table["cells"]}
    assert sorted(view["line_order"])==list(range(28))
    assert view["line_order"].index(11)==cross_block_order(page,gray)["line_order"].index(11)


@pytest.mark.parametrize("case",["duplicate_cell","broken_rule","no_rules","merged","single_block",
                                 "single_data_block","one_header_tier","prose","not_table","tall_row"])
def test_ambiguous_and_ineligible_tables_stay_in_previous_order(case):
    p,g=sample()
    if case=="duplicate_cell":
        p["lines"][13]["bbox"]=p["lines"][14]["bbox"]
    elif case=="broken_rule":
        g[169:210,240:242]=255
    elif case=="no_rules":
        g.fill(255)
    elif case=="merged":
        p["lines"][8]["bbox"][2]+=85
    elif case=="single_block":
        p["blocks"]=[dict(line_ids=list(range(28)))]
    elif case=="single_data_block":
        p["blocks"]=[dict(line_ids=list(range(7))),dict(line_ids=list(range(7,28)))]
    elif case=="one_header_tier":
        for l in p["lines"][:7]:
            l["bbox"][1::2]=[82,106]
    elif case=="prose":
        for l in p["lines"][7:27]:
            l["text"]="ข้อมูล"
    elif case=="not_table":
        p["regions"][0]["kind"]="chart"
    elif case=="tall_row":
        g[210:212,:]=255
    assert header_row_order(p,g)==cross_block_order(p,g)


@pytest.mark.parametrize("case",["frame","duplicate","missing","rotation","dewarped"])
def test_bad_partition_or_frame(case):
    p,g=sample()
    if case=="frame":
        g=g[:-1]
    elif case=="duplicate":
        p["blocks"][0]["line_ids"].append(4)
    elif case=="missing":
        p["regions"][0]["line_ids"].pop()
    else:
        p[case]=True
    with pytest.raises(ValueError):
        header_row_order(p,g)


def test_cli_emits_ids_and_does_not_overwrite_file(tmp_path,capsys,monkeypatch):
    p,g=sample()
    image=tmp_path/"im.png"
    path=tmp_path/"page.json"
    text=json.dumps(dict(pages=[p]),ensure_ascii=False)
    path.write_text(text)
    assert cv2.imwrite(str(image),g)
    monkeypatch.setattr("sys.argv",["thai_header_rows",str(image),str(path)])
    main()
    assert json.loads(capsys.readouterr().out)==header_row_order(p,g)
    assert path.read_text()==text
