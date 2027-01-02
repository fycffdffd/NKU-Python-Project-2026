"""本地桌面预览，所有输出标签由视觉模块产生。"""
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .draw import draw_face, font, TIPS
from .reference import ACTIONS,NAMES,predict

COLORS=("#a3b8cc","#57e1c1","#fcab78","#beafff","#64c8ff","#ff90b2","#efd86c")
FG="#edf5fa"
MUTED="#a8bed2"
MINT="#57e1c1"
AMBER="#ffc579"
HELP={**TIPS,"pose":"正对镜头，减小偏转","light":"调整环境光","occlusion":"检查眉眼或嘴部遮挡",
      "confidence":"动作不明确，请稍作保持","closed":"双眼闭合","calibrating":"保持自然表情"}
REGIONS={"smile":[61,291],"frown":[107,336,105,334],"surprise":[105,334,13,14],
         "open":[13,14,152],"wink":[159,145,386,374],"pout":[61,291,0,17],"neutral":[]}


def line(d,x,y,s,size=15,color=FG,bold=False,limit=364):
    f=font(size,bold)
    while size>11 and d.textlength(s,font=f)>limit:
        size-=1
        f=font(size,bold)
    d.text((x,y),s,fill=color,font=f,anchor="lt")


def annotated(frame,faces,mode="contour",mirror=False,hide=False,labels=True):
    out=frame.copy()
    h,w=out.shape[:2]
    for r in faces:
        if not r.detected or mode=="off":
            continue
        out=draw_face(out,r,mode)
        if hide:
            continue
        pts=np.rint(r.landmarks[:,:2]*(w,h)).astype('int32')
        for k in r.quality.get("tags",[]):
            for idx in REGIONS[k]:
                cv2.circle(out,tuple(pts[idx]),4,(15,30,40),-1,cv2.LINE_AA)
                cv2.circle(out,tuple(pts[idx]),3,(90,215,255),-1,cv2.LINE_AA)
            if k=="smile":
                for i,sign in [(61,-1),(291,1)]:
                    v=max(7,round(r.quality["span"]*w/r.width*.12))
                    cv2.arrowedLine(out,tuple(pts[i]),tuple(pts[i]+(sign*v,-v)),
                                    (90,215,255),2,cv2.LINE_AA,tipLength=.45)
    if mirror:
        out=cv2.flip(out,1)
    if hide or mode=="off" or not labels:
        return out
    for r in faces:
        if not r.detected:
            continue
        q=r.quality
        text=f"#{q['track_id']}  "+(" + ".join(NAMES[k] for k in q['tags']) or NAMES[predict(r)])
        f=font(14,True)
        length=min(w,int(f.getlength(text))+22)
        pill=Image.new("RGB",(length,26),"#0a2233")
        line(ImageDraw.Draw(pill),10,5,text,14,MINT if q["tags"] else AMBER,True,length-16)
        x=float(r.landmarks[1,0])
        x=int(np.clip((1-x if mirror else x)*w-length/2,0,max(0,w-length)))
        y=int(np.clip(r.landmarks[:,1].min()*h-35,0,max(0,h-26)))
        out[y:y+26,x:x+length]=np.asarray(pill)[:min(26,h),:,::-1]
    return out


def history_plot(d,history,t):
    left,right,top,bottom=22,378,391,449
    for y in (top,(top+bottom)//2,bottom):
        d.line((left,y,right,y),fill="#243c50")
    for i,k in enumerate(ACTIONS):
        prev=None
        for stamp,values in history:
            if k not in values:
                prev=None
                continue
            px=right-(t-stamp)*(right-left)/10000
            py=bottom-values[k]*(bottom-top)
            if prev and px>=left:
                d.line((*prev,px,py),fill=COLORS[i],width=2)
            prev=(px,py)
    line(d,22,457,"−10 s",12,MUTED)
    line(d,342,457,"现在",12,MUTED)


def challenge_panel(d, state):
    labels = dict(READY="准备", BASELINE="自然表情", CUE="请开始", PERFORM="动作采集",
                  RESET="放松复位", RETRY="补测准备", DONE="挑战结束", CANCELLED="已中止")
    accent = AMBER if state.phase in ("RETRY", "CANCELLED") else MINT
    line(d,22,145,labels[state.phase],16,accent,True)
    if state.remaining_ms is not None:
        line(d,252,145,f"剩余 {state.remaining_ms/1000:.1f} 秒",16,MUTED)
    line(d,22,185,state.prompt,28,FG,True)
    line(d,22,236,state.hint,17,accent)
    if not state.done:
        d.rounded_rectangle((22,278,378,289),5,fill="#32495c")
        if state.progress > .01:
            d.rounded_rectangle((22,278,22+356*state.progress,289),5,fill=accent)
        text = "连续观测" if state.phase in ("PERFORM","CUE") else "准备进度"
        line(d,22,306,f"{text}   {state.progress:.0%}",15,MUTED)
        line(d,217,306,"当前   "+state.observed,15,FG,limit=160)
    if state.feedback:
        line(d,22,361,"采集建议" if state.phase=="RETRY" else "本场反馈" if state.done else "本步反馈",15,MUTED)
        y = 391
        for note in state.feedback:
            # 最多两条，按中文字符折行，保留底部操作说明。
            for j in range(0,min(len(note),44),22):
                line(d,22,y,note[j:j+22],16,FG)
                y += 25
            y += 6
    elif state.phase == "READY":
        line(d,22,382,"看到目标后开始，做完请自然放松。",17,FG)
        line(d,22,420,"每步只做一次，采集失败可补测一次。",16,MUTED)
    elif state.phase == "PERFORM":
        line(d,22,386,"进度按连续识别时长估计。",16,MUTED)
        line(d,22,418,"保持分会在动作结束后计算。",16,MUTED)


def dashboard(frame,faces,engine,fps=0.,mode="contour",prompt=None,mirror=False,selected=0,
              challenge_state=None):
    r=faces[selected%len(faces)]
    q=r.quality
    hidden=bool(prompt or challenge_state or engine.cal.active)
    scale=min(870/frame.shape[1],654/frame.shape[0])
    w,h=max(1,round(frame.shape[1]*scale)),max(1,round(frame.shape[0]*scale))
    shown=annotated(cv2.resize(frame,(w,h)),faces,mode,mirror,hidden,engine.max_faces>1)
    side=Image.new("RGB",(400,654),"#0e1d2d")
    d=ImageDraw.Draw(side)
    def text(x,y,*args):
        line(d,x,y,*args)
    text(22,20,"FACE VISION    /    09",15,MINT,True)
    text(248,21,q.get("backend","MediaPipe"),14,MUTED)
    track=q.get("track_id")
    pred=predict(r)
    title=" + ".join(NAMES[k] for k in q.get("tags",[])) or NAMES[pred]
    if engine.max_faces>1 and track:
        title=f"#{track}    "+title
    if engine.cal.active:
        title="个人校准"
    elif challenge_state:
        s = challenge_state
        title=f"表情挑战    {s.step_id} / {s.step_count}" + ("    补测" if s.attempt==2 else "")
    elif prompt:
        title=prompt[0]
    text(22,52,title,26,FG,True)
    problems=q.get("rejection",[])+q.get("flags",[])
    tips=list(dict.fromkeys(HELP[k] for k in problems if k in HELP and k!="calibrating"))
    if q.get("partial"):
        tips=[f"短时遮挡，沿用 {q['continuity_ms']} ms 前的稳定结果" if "continuity_ms" in q
                  else ("嘴部被遮挡，请露出嘴部再确认口型" if "mouth" in q.get("hidden_regions",[])
                        else "眼部被遮挡，请露出双眼再确认动作")]
    elif not tips and q.get("small_review",{}).get("used"):
        tips=["已放大复核，靠近镜头可增加面部细节"]
    if prompt:
        tips=[HELP[k] for k in q["flags"] if k in HELP]
    if challenge_state and not engine.cal.active:
        tips=[]
        ok = ("仅顺序练习" if s.practice else "合成模板 · 仅供联调" if s.synthetic else "示范模板")
    else:
        ok="已校准" if q.get("calibrated") else "通用模型"
        ok+=("    光照补偿" if q.get("enhanced") else "    画面正常")
    text(22,94,"   ".join(tips[:2]) if tips else ok,
         15,AMBER if tips else MUTED)
    d.line((22,124,378,124),fill="#2b4258")
    if engine.cal.active:
        text(22,176,"请正对镜头，放松眉眼，自然合唇",20,FG,True)
        text(22,228,"持续 3 秒，至少采集 15 个有效帧",16,MUTED)
        v=engine.cal.progress
        d.rounded_rectangle((22,270,378,281),5,fill="#32495c")
        if v>.01:
            d.rounded_rectangle((22,270,22+356*v,281),5,fill=MINT)
        text(22,306,f"有效进度  {v:.0%}",18,MINT)
        text(22,382,"转头、遮挡或中断会重新计时",15,MUTED)
        text(22,416,"校准结束后按空格开始挑战" if challenge_state else "按 R 取消校准",15,MUTED)
    elif challenge_state:
        challenge_panel(d, challenge_state)
    elif prompt:
        text(22,181,prompt[1],22,MINT,True)
        text(22,239,prompt[2],18)
        text(22,319,"准备时调整动作，保持时计分",16,MUTED)
        text(22,355,"测试期间隐藏预测和动作提示点",16,MUTED)
        if prompt[0]=="动作测试":
            text(22,433,"可先按 C 校准，再按空格开始",17,MINT)
    else:
        text(22,141,"面部动作",13,MUTED)
        text(124,141,"分类分数",13,MUTED)
        text(268,141,"动作强度",13,MUTED)
        for i,k in enumerate(ACTIONS):
            y=169+i*26
            active=k in q.get("tags",[])
            d.ellipse((22,y+4,29,y+11),fill=COLORS[i])
            text(38,y,(str(i+1)+" " if engine.profile else "")+NAMES[k],14,FG if active else MUTED,active)
            for j,values in enumerate([r.action_scores,q.get("intensity",{})]):
                x=124+j*144
                val=values.get(k,0.)
                color=COLORS[i] if j else "#9ab7d2"
                d.rounded_rectangle((x,y+5,x+68,y+10),2,fill="#2c4358")
                unavailable=(j==1 and q.get("partial") and k not in
                             ({"wink","frown"} if q.get("occlusion_branch") in ("mouth","fabric") else {"smile","open","pout"}))
                if q.get("tags") and not unavailable and val>.01:
                    d.rounded_rectangle((x,y+5,x+68*val,y+10),2,fill=color)
                text(x+75,y,f"{val:.0%}" if q.get("tags") and not unavailable else "—",13,color)
        current=q.get("ongoing",{}).get(pred)
        if q.get("partial"):
            text(22,361,"遮挡区域的动作强度暂不显示",15,AMBER,True)
        elif current and engine.video:
            phase={"onset":"出现","hold":"保持","falling":"回落"}[current["phase"]]
            text(22,361,f'{NAMES[pred]}   {phase}   {current["duration_ms"]/1000:.1f} s     峰值  {current["peak"]:.0%}',15,FG,True)
        else:
            text(22,361,"最近 10 秒" if engine.video else "单帧特征分析",15,FG,True)
        if engine.video:
            history_plot(d,engine.tracks[track].timeline.history if track else [],r.timestamp_ms)
        else:
            c=q.get("adjusted",{}) if q.get("tags") and not q.get("partial") else {}
            for j,(k,label) in enumerate([("smile","嘴角上扬"),("brow_down","眉头下压"),
                                          ("gap","唇距 / 眼距"),("blink_diff","闭眼系数差")]):
                text(22+184*(j%2),399+33*(j//2),label,14,MUTED)
                text(120+184*(j%2),399+33*(j//2),f"{c[k]:.2f}" if k in c else "—",14,FG)
        a=q.get("pose")
        if a:
            text(22,488,f'转头 {a["yaw"]:+.0f}°     俯仰 {a["pitch"]:+.0f}°     歪头 {a["roll"]:+.0f}°'+
                 ("    已补偿" if a["corrected"] else ""),14,MUTED)
        delta=q.get("logit_delta",{})
        if engine.profile and engine.video:
            count=len(engine.profile.means)
            text(22,516,engine.notice or f"已登记 {count}/7 类，至少两类后启用修正",14,MINT)
        elif q.get("last_event"):
            names={**NAMES,"blink":"眨眼","double_blink":"连续眨眼"}
            ev=q["last_event"]
            text(22,516,f'已记录 {names[ev["action"]]}    {ev["duration_ms"]} ms',14,MINT)
        elif delta:
            top=max(delta,key=lambda k:abs(delta[k]))
            kind=dict(appearance="外观",network="网络输出",blendshapes="表情系数",geometry="几何与动作")[top]
            text(22,516,f"移除{kind}后，{NAMES[pred]}网络得分变化  {-delta[top]:+.2f}",14,MINT)
    d.line((22,550,378,550),fill="#2b4258")
    speed=f"{fps:.1f} FPS" if fps else ("视频流" if engine.video else "单张图像")
    text(22,567,f"{speed}       {r.process_ms:.1f} ms       {sum(f.detected for f in faces)} 人",15)
    hint="Tab  切换人物" if engine.max_faces>1 else ("C  校准    R  重置" if engine.video else "S  保存")
    if challenge_state:
        hint = ("空格  开始挑战" if challenge_state.phase=="READY" else
                "空格  关闭结果" if challenge_state.done else "Q  取消本场，不生成成绩")
    elif prompt:
        hint="空格  开始" if prompt[0]=="动作测试" else ("成绩已保存" if prompt[0]=="测试完成" else "测试中自动保存成绩")
    elif engine.video:
        hint+="     S  保存"
        if engine.profile:
            hint="数字 1–7  学习对应动作     C  校准     R  重置校准"
    text(22,598,hint,14,MUTED)
    text(22,624,"M  切换轮廓 / 网格 / 原图      Q  退出",14,MUTED)
    out=np.full((654,w+400,3),(28,18,10),np.uint8)
    out[(654-h)//2:(654-h)//2+h,:w]=shown
    out[:,w:]=np.asarray(side)[:,:,::-1]
    return out
