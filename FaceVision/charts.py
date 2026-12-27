"""将本地实验结果写成自包含的离线 HTML，图表同时另存为 SVG。"""
from pathlib import Path
import json,csv
from decimal import Decimal,ROUND_HALF_UP
from html import escape
from vision.reference import NAMES,ACTIONS

TEAL="#007966"; INK="#112f40"; ORANGE="#bd5026"; BLUE="#336bb2"
CSS="""
*{box-sizing:border-box} body{background:#edf2f3;color:#112f40;font:16px/1.72 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1050px;margin:32px auto;padding:0 18px}header{background:#112f40;color:white;padding:32px 38px;border-radius:16px}
small{color:#78e1c5;letter-spacing:2px}h1{font-size:32px;margin:10px 0} h2{font-size:23px;margin:0 0 8px}
section{background:white;margin:18px 0;border-radius:16px;padding:26px 36px;break-inside:avoid}p{margin:7px 0 14px}
svg{width:100%;display:block;max-height:500px}section p{color:#496374}
.key{display:flex;gap:15px;flex-wrap:wrap;margin:22px 0 0}.key div{background:#204659;flex:1;min-width:155px;padding:16px;border-radius:10px}
b{display:block;font:600 30px/1.4 Arial;color:#83eed1}footer{padding:10px 0 36px;color:#50697a}
section{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #d5e2e6;padding:7px 5px}th{color:#32647a}th:first-child,td:first-child{text-align:left}
@media(max-width:650px){section,header{padding:16px}body{font-size:13px}h1{font-size:24px}h2{font-size:18px}main{padding:0 8px}}
@media print{body{background:white}main{margin:0}header,.key div{color:#112f40;background:white}b,small{color:#007966}}
"""
def pct(a):
    if a is None:
        return "—"
    return str((Decimal(str(a))*100).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))+"%"


def text(x,y,s,size=16,fill=INK,anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'


def rect(x,y,w,h,color):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{color}"/>'


def chart(folder,name,height,body):
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{name}" '
         f'viewBox="0 0 900 {height}" font-family="Microsoft YaHei, sans-serif">'
         +rect(0,0,900,height,"white")+body+"</svg>")
    (folder/(name+".svg")).write_text(svg,encoding="utf8")
    return svg


def bars(folder,name,values):
    buf=""
    for j,(label,v,color,note) in enumerate(values):
        y=j*40+12
        buf+=text(10,y+17,label)+rect(188,y,440,21,"#e6eef0")+rect(188,y,440*v,21,color)
        buf+=text(645,y+17,pct(v),17,color)+text(745,y+17,note,15)
    return chart(folder,name,40*len(values)+10,buf)


def matrix(folder,name,m):
    columns=[*ACTIONS,"uncertain","no_face"]
    buf=text(10,27,"真值 ↓   预测 →",14)
    for j,k in enumerate(columns):
        buf+=text(150+j*86,27,NAMES[k],15,INK,"middle")
    targets=[k for k in ACTIONS if m["per_class"][k]["n"]]
    for i,k in enumerate(targets):
        y=40+i*44
        buf+=text(10,y+25,NAMES[k])
        for j,h in enumerate(columns):
            n=m["confusion"][k][h]
            x=110+j*86
            color="#edf3f6" if not n else TEAL if k==h else ORANGE
            buf+=rect(x,y,81,39,color)+text(x+40,y+26,n,17,"white" if n else "#748d98","middle")
    return chart(folder,name,46+44*len(targets),buf)


def scores(m):
    buf="<table><tr><th>动作</th><th>正确 / 样本</th><th>精确率</th><th>召回率</th><th>F1</th></tr>"
    for k,r in m["per_class"].items():
        if not r["n"]:
            continue
        buf+=f'<tr><td>{NAMES[k]}</td><td>{r["correct"]} / {r["n"]}</td>'
        buf+="".join(f"<td>{pct(r[j])}</td>" for j in ("precision","recall","f1"))+"</tr>"
    return buf+"</table>"


def build(folder,trial=False):
    folder=Path(folder)
    def load(k):
        return json.loads((folder/(k+".json")).read_text(encoding="utf8"))
    figs=folder/"charts"
    figs.mkdir(exist_ok=True)
    if trial:
        base=load("score")
        title="个人动作测试"+(" · 已完成" if base["complete"] else " · 进行中")
        intro="按轮次计分。保持阶段至少取五帧，超过半数的标签才有效。无多数、拒判与漏检均计错。"
        cards=[("轮次准确率",pct(base["accuracy"])),("正确轮数",f'{base["correct"]} / {base["n"]}'),
               ("有效回答比例",pct(base["coverage"]))]
    else:
        reg=load("regression")
        base=reg["original"]
        ck=load("cross")
        net=load("temporal")
        speed=load("v11_timing")
        stress,prior=load("stress"),load("v10/stress")
        combo,old_combo=load("combined"),load("v10/combined")
        old_ck=load("v10/cross")
        extra=load("holdout")
        initial=load("v10/holdout")
        video=load("continuity")
        title="七类面部动作识别实验"
        intro="V11 沿用此前的评估样本，部分错例用于改进算法。各组分别统计，拒判和漏检均计错。"
        cards=[("固定回归 · 七类",pct(base["accuracy"])),("CK+ · 四类对照",pct(ck["accuracy"])),
               ("FEI · 两类对照",pct(extra["fei"]["accuracy"]))]
    out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
         f"<title>{title}</title><style>{CSS}</style><main><header><small>FACE VISION　 /　 11</small>",
         f'<h1>{title}</h1><p>{intro}</p><div class="key">',
         *(f"<div>{k}<b>{v}</b></div>" for k,v in cards),"</div></header>"]
    def panel(h,desc,graphic):
        out.append(f"<section><h2>{h}</h2><p>{desc}</p>{graphic}</section>")
    panel("01　逐类结果",f'共 {base["n"]} 项，正确 {base["correct"]} 项。横线表示分母为零或缺少样本。'
          +("" if trial else "固定图库参与过开发，不能代表新用户的摄像头准确率。"),scores(base))
    panel("02　混淆矩阵","绿色为正确判定，橙色为错判或无法判定。单元格为样本数。",matrix(figs,"七类混淆矩阵",base))
    if not trial:
        def comparison(groups):
            return [(label+" · "+version,r["accuracy"],color,f'{r["correct"]} / {r["n"]}')
                    for label,old,new in groups for version,r,color in (("V10",old,BLUE),("V11",new,TEAL))]
        panel("03　相同样本的版本对照","横条表示答对数占全部样本的比例。两版使用相同的照片、标签和评分方式。"
              "各图库覆盖的动作不同，不能合并计算七类准确率。",
              bars(figs,"版本对照",comparison([("CK+",old_ck,ck),("FEI",initial["fei"],extra["fei"]),
                                            ("低清新闻照",initial["field"],extra["field"])])))
        panel("03a　复杂画面下的七类识别","每组都从同一批 160 张原图合成。低清组缩小后压缩，组合组同时模拟歪头、变暗和压缩。"
              "V11 在判断遮挡后复核可见区域，低清照片也参考局部轮廓。压力测试参与了开发。"
              f'模拟布料遮嘴和有纹理的镜片遮眼分别定位到 {stress["cloth"]["located"]} 和 {stress["lens"]["located"]} 处。'
              f'原图误报遮挡 {stress["original"]["flags"]} 处。定位成功后仍可能认错动作。',
              bars(figs,"复杂画面",comparison([("低清",prior["low"],stress["low"]),("组合干扰",old_combo,combo),
                                       ("布料遮嘴",prior["cloth"],stress["cloth"]),("镜片遮眼",prior["lens"],stress["lens"])])))
        panel("03b　遮嘴时哪些动作最难辨认","表中是真实标签与预测标签的交叉计数。嘴部特征被覆盖后，"
              "仅凭眼睛、眉毛和脸部轮廓，仍难区分惊讶、张嘴和嘟嘴。模拟纹理无法代表所有真实遮挡。",
              matrix(figs,"布料遮嘴混淆矩阵",stress["cloth"]))
        scenarios=[("低清",stress["low"]),("组合干扰",combo),("布料遮嘴",stress["cloth"]),("镜片遮眼",stress["lens"])]
        table="<table><tr><th>真实动作</th>"+"".join(f"<th>{label}</th>" for label,_ in scenarios)+"</tr>"
        for k in ACTIONS:
            table+=f"<tr><td>{NAMES[k]}</td>"
            for _,scenario in scenarios:
                entry=scenario["per_class"][k]
                style=' style="color:#aa451f;font-weight:bold"' if entry["recall"]<.90 else ""
                table+=f'<td{style}>{entry["correct"]}/{entry["n"]} · {pct(entry["recall"])}</td>'
            table+="</tr>"
        panel("03c　各动作在不同干扰下的召回率","橙色标出召回率低于 90% 的项目。每列使用相同原图，"
              "一项测量中每张只计一次。单眼眨眼只有 10 张，错 1 张便相差 10 个百分点。"
              f'另测 {stress["closed"]["n"]} 张双眼闭合对照图，误判单眼眨眼 {stress["closed"]["false_wink"]} 张，'
              f'给出任意七类标签 {stress["closed"]["accepted"]} 张。双眼闭合不计入七类分母。',table+"</table>")
        with (folder/"variable_rows.csv").open(encoding="utf8") as f:
            samples=list(csv.DictReader(f))
        def result(case,version):
            batch=[row for row in samples if row["condition"]==case]
            n=len(batch)
            correct=sum(row[version]==row["target"] for row in batch)
            return dict(n=n,correct=correct,accuracy=correct/n)
        panel("03d　改变干扰参数后复测","沿用同一批原图。随机改变缩小比例，或改变遮挡位置、尺寸、纹理和角度。"
              "这组随机干扰用于定位 V10 错误和调整复核规则。"
              "各横条对应 160 张照片，仍缺少独立的真实遮挡视频。",
              bars(figs,"随机干扰复测",comparison([(label,result(k,"V10"),result(k,"V11"))
                   for k,label in (("soft","低清"),("lip","遮嘴"),("eye","遮眼"))])))
        def paired(batch):
            n=len(batch)
            before=sum(r["target"]==r["V10"] for r in batch)
            after=sum(r["target"]==r["V11"] for r in batch)
            fixed=sum(r["target"]==r["V11"]!=r["V10"] for r in batch)
            lost=sum(r["target"]==r["V10"]!=r["V11"] for r in batch)
            return (f"<td>{before}/{n} · {pct(before/n)}</td><td>{after}/{n} · {pct(after/n)}</td>"
                    f"<td>{fixed}</td><td>{lost}</td>")
        def head(label):
            return (f"<table><tr><th>{label}</th><th>V10</th><th>V11</th>"
                    "<th>纠正</th><th>新增错误</th></tr>")
        table=head("随机遮嘴")
        for k in ACTIONS:
            batch=[r for r in samples if r["condition"]=="lip" and r["target"]==k]
            table+=f"<tr><td>{NAMES[k]}</td>"+paired(batch)+"</tr>"
        panel("03e　遮嘴时各动作的变化","按真实动作统计召回率。纠正指原本未答对、本次答对的照片。"
              "新增错误指此前答对、本次未答对的照片。人工遮挡没有改变原始动作标签。",table+"</table>")
        with (folder/"extra_seeds.csv").open(encoding="utf8") as f:
            repeated=list(csv.DictReader(f))
        table=head("随机种子与部位")
        for seed in sorted(set(r["seed"] for r in repeated),key=int):
            for k,name in [("lip","嘴"),("eye","眼")]:
                batch=[r for r in repeated if r["seed"]==seed and r["condition"]==k]
                table+=f"<tr><td>{seed} · {name}</td>"+paired(batch)+"</tr>"
        panel("03f　六组遮挡复测","V11 开发时已查看这六组结果。"
              "每组都复用相同的 160 张照片。不同种子只增加遮挡的变化，不能增加独立人物数。"
              "V10 使用上版存档，两列均未做个人校准。",table+"</table>")
        with (folder/"fresh_seeds.csv").open(encoding="utf8") as f:
            development=list(csv.DictReader(f))
        with (folder/"confirm_seeds.csv").open(encoding="utf8") as f:
            fresh=list(csv.DictReader(f))
        def rate(group,key):
            n=len(group)
            hits=sum(r[key]==r["target"] for r in group)
            return f"{hits}/{n} · {pct(hits/n)}"
        def compare(label,group):
            return "<tr><td>"+label+"</td>"+"".join(
                "<td>"+rate(group,key)+"</td>" for key in ("V10","V11","calibrated"))+"</tr>"
        def cols(first):
            return ("<table><tr><th>"+first+"</th><th>V10</th><th>V11 无参考</th>"
                    "<th>V11 有参考</th></tr>")
        table=cols("随机遮嘴")
        old=[r for r in repeated if r["condition"]=="lip" and int(r["seed"])>=270713]
        table+=compare("原后三组",old)
        table+=compare("原后三组 · 排除同图",[r for r in old if r["file"]!=r["reference"]])
        table+=compare("另三组 · 开发",development)
        for seed in sorted({r["seed"] for r in fresh}):
            table+=compare(seed,[r for r in fresh if r["seed"]==seed])
        table+=compare("新三组合计",fresh)
        table+=compare("新三组 · 排除同图",[r for r in fresh if r["file"]!=r["reference"]])
        panel("03g　严重遮嘴与个人校准","每人取自然表情原图作参考，关闭视频记忆。新三组只改变遮挡参数。"
              "每组 30 张中性样本由参考图本身生成，容易高估成绩。排除同图后保留 130 张不同照片，"
              "覆盖其余六类，仍可输出七类。校准失败、漏检和拒判均保留在分母内，校准失败时沿用通用模型。",table+"</table>")
        table=cols("新三组 · 召回率")
        for k in ACTIONS:
            table+=compare(NAMES[k]+("（同图）" if k=="neutral" else ""),
                           [r for r in fresh if r["target"]==k])
        panel("03h　新遮挡下的分类表现","同一人同一动作在每组各计一次。"
              "复测只增加遮挡形状的多样性，各动作的样本数并非不同人数。",table+"</table>")
        table="<table><tr><th>CK+ 中性对照</th><th>可用参考</th><th>无参考</th><th>有参考</th></tr>"
        for file,label in [("rest_pairs","第二段 · 开发"),("rest_new","第三段 · 开发"),("rest_final","第四段 · 复测")]:
            with (folder/(file+".csv")).open(encoding="utf8") as f:
                pairs=list(csv.DictReader(f))
            for row in pairs:
                row["target"]="neutral"
            table+=f'<tr><td>{label}</td><td>{sum(int(r["enrolled"]) for r in pairs)}/{len(pairs)}</td>'
            table+="<td>"+rate(pairs,"before")+"</td><td>"+rate(pairs,"after")+"</td></tr>"
        panel("03i　换一张中性照片后能否保持中性","同一人第一段序列的首帧用于登记，第二至第四段的首帧用于合成遮嘴。"
              "登记失败时使用无参考预测。三个组的人物有重叠，第四段使用此前未参与调整的照片。这里仅测中性召回率。",table+"</table>")
        panel("04　CK+ 跨库回归",f'CK+ 共 {ck["people"]} 人、{ck["n"]} 张，答对 {ck["correct"]} 张。'
              '每人取文件名排序第一张中性照，并使用全部快乐、愤怒、惊讶峰值图。快乐和愤怒分别近似映射为微笑和皱眉。'
              '模型仍可输出完整七类，其他输出计错。无张嘴、单眼眨眼、嘟嘴真值，无法估计这三类召回率。'
              f'惊讶被判成张嘴的次数在 V10 为 {old_ck["confusion"]["surprise"]["open"]} 次，在 V11 为 {ck["confusion"]["surprise"]["open"]} 次。开发时参考了本图库的失败案例，不能作为盲测成绩。',matrix(figs,"CK跨库回归",ck)+scores(ck))
        items=[]
        for k,label in [("fei","原图"),("fei_mouth","遮嘴"),("fei_eye","遮右眼")]:
            v=extra[k]
            items.append((label,v["accuracy"],TEAL if k=="fei" else BLUE,f'{v["correct"]} / {v["n"]}'))
        panel("05　FEI 跨库回归",f'V10 原图测试答对 {initial["fei"]["correct"]}/400。200 人各有一张中性和一张微笑，'
              '没有参与模型训练。下方为最终版本，另外两组是在原图上以眼距确定大小、以鼻尖或眼角定位的椭圆遮挡。'
              '每组均保留七种预测选项。只覆盖两类真值，无法据此估计其他五类的表现。',
              bars(figs,"FEI新图库",items)+scores(extra["fei"]))
        first=initial["field"]
        field=extra["field"]
        panel("06　低清图片挑战",f'从 muxspace 另取未用于训练的新闻照，按肉眼观察标记张嘴 20 张和惊讶 15 张。'
              f'V10 答对 {first["correct"]}/35。V11 答对 {field["correct"]}/35，'
              f'全部样本中有 {field["n"]-field["accepted"]} 张未给出判断。标签由单人筛选，含模糊、侧脸与说话画面。'
              '这批样本用于排查问题，不具备独立验证效力。',matrix(figs,"低清挑战",field))
        panel("07　时序滤波",f'{net["people"]} 人的静态分数合成 {net["sequences"]} 段，共 {net["frames"]:,} 帧。'
              '每段包含中性、动作保持与恢复，加入随机噪声和突发干扰。右列为真实类别未变时预测标签切换的次数。'
              '相邻帧相关，不能据此估算真实视频准确率。',
              bars(figs,"时序滤波",[(s,net[k]["accuracy"],c,f'{net[k]["extra_switches"]:,} 次误跳')
                   for k,s,c in (("raw","原始输出",ORANGE),("ema","固定平滑",BLUE),("net","时序神经网络",TEAL))]))
        items=[]
        for k,label in (("mouth","遮嘴"),("right_eye","遮右眼")):
            a=reg[k]
            items.extend([(label+" · 定位率",reg["checks"][k+"_located"]/a["n"],BLUE,f'{a["n"]} 张'),
                          (label+" · 有效回答",a["accepted"]/a["n"],TEAL,f'{a["accepted"]} 张'),
                          (label+" · 总准确率",a["accuracy"],ORANGE,f'{a["correct"]} 张正确')])
        panel("08　纯色矩形遮挡压力测试","定位率反映是否标出了遮挡位置，有效回答比例反映是否给出了类别。"
              "总准确率把所有拒判计错。静态遮嘴时仍可能混淆张嘴与惊讶。实际口罩、手部和墨镜尚未验证。",bars(figs,"局部遮挡",items))
        panel("09　短暂遮嘴与动作切换",
              f'连续三次输入同一清晰帧的预测，120 毫秒后输入遮嘴帧特征。保持动作时沿用 {video["hold"]["carried"]} 次，'
              f'切换到同一人的另一个动作时沿用 {video["switch"]["carried"]} 次。'
              '控制实验重放预先提取的静帧特征，未测量真实视频准确率。',
              bars(figs,"动作保持与切换",[(label,video[k]["accuracy"],color,f'{video[k]["correct"]} / {video[k]["n"]}')
                        for k,label,color in [("hold","动作保持",TEAL),("switch","动作切换",ORANGE)]]))
        panel("10　个人增量学习",f'登记 {reg["checks"]["enrolled"]} 份单人动作样本。用同一照片的伽马变换与 JPEG 压缩版本比较。'
              '当个人档案不含通用模型的首选类别时，保留通用模型判断。两次输入共享原图，仅验证对图像扰动的适应性。重新拍摄的收益尚未验证。',
              bars(figs,"个人增量学习",[(s,reg[k]["accuracy"],c,f'{reg[k]["correct"]} / {reg[k]["n"]}')
                   for k,s,c in (("before","通用模型",BLUE),("after","个人档案",TEAL))]))
        panel("11　实际视频耗时",f'同一段 {speed["auto"]["frames"]} 帧视频，预热 {speed["auto"]["warmup"]} 帧。'
              '计时覆盖模型处理，不含视频解码和界面绘制。视频无逐帧真值，仅用来评估速度与流程。',
              "<table><tr><th>推理后端</th><th>检出帧</th><th>中位耗时</th><th>P95 耗时</th></tr>"+
              "".join(f'<tr><td>{escape(v["backend"])}</td><td>{v["detected"]}</td><td>{v["median_ms"]} ms</td><td>{v["p95_ms"]} ms</td></tr>'
                      for v in (speed["cpu"],speed["auto"]))+"</table>")
        timings=load("texture_timing")
        lines="<table><tr><th>遮挡</th><th>版本</th><th>计时张数</th><th>中位耗时</th><th>P95</th></tr>"
        for k,label in (("cloth","布料遮嘴"),("lens","镜片遮眼")):
            for version,v in timings[k].items():
                version="有参考" if version=="reference" else "无参考"
                lines+=(f'<tr><td>{label}</td><td>{version}</td><td>{v["n"]}</td>'
                        f'<td>{v["median_ms"]:.2f} ms</td><td>{v["p95_ms"]:.2f} ms</td></tr>')
        panel("12　纹理复核的耗时","每组取固定压力测试中的前 45 张，预热 5 张。V11 交替关闭和开启参考图差分，不含登记时间。"
              "单图计时包含人脸检测、动作分类和复核，不计入图像合成或文件读取时间。",lines+"</table>")
    out.append("<footer>FaceVision V11　·　仅识别可见面部动作，不能据此推断真实心理状态。</footer></main></html>")
    path=folder/"report.html"
    path.write_text("".join(out),encoding="utf8")
    return path


if __name__=="__main__":
    print(build(Path(__file__).resolve().parent/"results"))
