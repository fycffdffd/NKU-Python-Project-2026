"""从一段已导出的 events.csv 生成分人、分动作的时间轴和事件明细。"""
import csv
from collections import Counter
from html import escape
from pathlib import Path
from charts import CSS,rect,text,TEAL,ORANGE
from vision.reference import NAMES

LABELS={**NAMES,"blink":"眨眼","double_blink":"连续眨眼"}
END=dict(eof="流结束",gap="时间中断",resize="画幅变化",lost="跟踪中断",
         release="动作结束",quality="画面不可靠",reopen="重新睁眼")


def render(folder,first,last):
    folder=Path(folder)
    with (folder/"events.csv").open(encoding="utf-8-sig") as f:
        events=sorted(csv.DictReader(f),key=lambda e:int(e["start_ms"]))
    counts=Counter((int(e["track_id"]),e["action"]) for e in events)
    lanes={key:i for i,key in enumerate(sorted(counts))}
    def pos(stamp):
        return 195+(int(stamp)-first)*630/max(1,last-first)
    body=[]; rows=[]
    for (i,k),j in lanes.items():
        y=52+38*j
        body.extend((text(10,y+15,f"#{i}　{LABELS[k]}"),rect(195,y,630,16,"#e6eef0"),
                     text(845,y+15,f"{counts[i,k]} 次",14)))
    for i in range(6):
        t=first+(last-first)*i/5
        body.append(text(195+126*i,27,f"{t/1000:.2f} s",14,anchor="middle"))
    for e in events:
        i=int(e["track_id"])
        k=e["action"]
        y=52+38*lanes[i,k]
        x=pos(e["start_ms"])
        body.extend((rect(x,y,max(2,pos(e["end_ms"])-x),16,TEAL),
                     rect(pos(e["peak_ms"])-1,y-2,3,20,ORANGE)))
        cells=[f'#{i}　{LABELS[k]}',*(f'{int(e[t+"_ms"])/1000:.3f}' for t in ("start","peak","end","duration")),
               f'{float(e["peak"]):.1%}',END[e["reason"]]]
        rows.append("<tr>"+"".join("<td>"+escape(c)+"</td>" for c in cells)+"</tr>")
    height=60+len(lanes)*38
    timeline=(f'<svg viewBox="0 0 900 {height}" style="max-height:none">'+"".join(body)+"</svg>"
              if events else "<p>本段没有达到持续时间和质量要求的事件。</p>")
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>动作时间轴</title><style>{CSS}</style><main><header><small>FACE VISION　 /　 09</small>
    <h1>动作时间轴</h1>时长 {(last-first)/1000:.2f} 秒　·　共 {len(events)} 条记录</header>
    <section><h2>轨迹与动作</h2><p>绿色区间表示持续时间，橙线标出强度峰值。轨迹编号仅在本段内有效。
    两次眨眼也会单独计入眨眼次数。中断或流结束时仅能确认已观察到的时长。</p>{timeline}</section>
    <section style="overflow:auto"><h2>事件明细</h2><p>时间单位为秒。强度表示动作信号大小。</p><table>
    <tr><th>动作</th><th>开始</th><th>峰值时刻</th><th>结束</th><th>持续</th><th>强度</th><th>原因</th></tr>
    {''.join(rows)}</table></section></main></html>"""
    (folder/"events.html").write_text(html,encoding="utf8")
