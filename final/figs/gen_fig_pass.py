# Emits fig_pass.drawio and fig_pass.svg from the same geometry.
from xml.sax.saxutils import escape as esc
def q(s): return esc(s,{'"':'&quot;'})
cells=[]; svg_bg=[]; svg_fg=[]; n=[0]
F="fontFamily=Helvetica;html=1;whiteSpace=wrap;"
# a label = list of lines; a line = list of runs (text, flags) flags: b,i,m(mono),s(sub),sm(small)
def html(lines):
    out=[]
    for ln in lines:
        h=""
        for t,f in ln:
            f=set(f.split(",")) if f else set()
            t=esc(t)
            if "s" in f: t=f"<sub>{t}</sub>"
            if "m" in f: t=f'<font face="Courier New">{t}</font>'
            if "sm" in f: t=f'<span style="font-size:10.5px">{t}</span>'
            if "i" in f: t=f"<i>{t}</i>"
            if "b" in f: t=f"<b>{t}</b>"
            h+=t
        out.append(h)
    return "<br>".join(out)
def tspans(ln,size):
    o=""
    for t,f in ln:
        f=set(f.split(",")) if f else set()
        a=[]
        if "b" in f: a.append('font-weight="700"')
        if "i" in f: a.append('font-style="italic"')
        if "m" in f: a.append('font-family="Courier New, Liberation Mono, monospace"')
        sz=size-1.5 if "sm" in f else size
        if "s" in f: a.append('baseline-shift="sub"'); sz=8
        a.append(f'font-size="{sz}"')
        o+=f'<tspan {" ".join(a)}>{esc(t)}</tspan>'
    return o
def nid(): n[0]+=1; return f"c{n[0]}"
def box(lines,X,Y,W,H,fill="#FFFFFF",stroke="#000000",sw=1,dashed=False,rounded=False,
        align="center",valign="middle",color="#000000",size=11,layer=None,extra=""):
    i=nid()
    st=(F+f"fontSize={size};fillColor={fill};strokeColor={stroke};strokeWidth={sw};fontColor={color};"
        +("dashed=1;" if dashed else "")+(f"rounded=1;arcSize=50;" if rounded else "rounded=0;")
        +f"align={align};verticalAlign={valign};"+extra)
    cells.append(f'<mxCell id="{i}" value="{q(html(lines))}" style="{st}" vertex="1" parent="1"><mxGeometry x="{X}" y="{Y}" width="{W}" height="{H}" as="geometry"/></mxCell>')
    L=layer if layer is not None else svg_fg
    rx=H/2 if rounded else 0
    L.append(f'<rect x="{X}" y="{Y}" width="{W}" height="{H}" rx="{rx}" fill="{fill if fill!="none" else "none"}" stroke="{stroke}" stroke-width="{sw}"'+(' stroke-dasharray="4 3"' if dashed else '')+'/>')
    lh=size+3; nl=len(lines)
    if align=="center": tx=X+W/2; anc="middle"
    elif align=="left": tx=X+10; anc="start"
    else: tx=X+W-8; anc="end"
    y0 = Y+H/2-(nl-1)*lh/2+size*0.35 if valign=="middle" else Y+4+size
    for k,ln in enumerate(lines):
        L.append(f'<text x="{tx}" y="{y0+k*lh}" text-anchor="{anc}" fill="{color}" font-size="{size}">{tspans(ln,size)}</text>')
    return dict(id=i,x=X,y=Y,w=W,h=H)
def edge(s,t,pts,label="",dashed=False,color="#000000",lpos=None,ex=None,en=None):
    """pts: full polyline in absolute coords (first on source, last on target)"""
    i=nid()
    st=F+f"fontSize=10;edgeStyle=orthogonalEdgeStyle;rounded=0;endArrow=block;endSize=5;strokeColor={color};fontColor={color};labelBackgroundColor=#ffffff;"+("dashed=1;" if dashed else "")
    def rel(b,p): return ((p[0]-b["x"])/b["w"],(p[1]-b["y"])/b["h"])
    a=rel(s,pts[0]); b=rel(t,pts[-1])
    st+=f"exitX={a[0]:.4f};exitY={a[1]:.4f};entryX={b[0]:.4f};entryY={b[1]:.4f};"
    g='<mxGeometry relative="1" as="geometry">'
    if len(pts)>2: g+='<Array as="points">'+"".join(f'<mxPoint x="{p[0]}" y="{p[1]}"/>' for p in pts[1:-1])+'</Array>'
    g+='</mxGeometry>'
    cells.append(f'<mxCell id="{i}" value="{q(label)}" style="{st}" edge="1" parent="1" source="{s["id"]}" target="{t["id"]}">{g}</mxCell>')
    d="M"+" L".join(f"{p[0]},{p[1]}" for p in pts)
    svg_fg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1"'+(' stroke-dasharray="4 3"' if dashed else '')+' marker-end="url(#ah)"/>')
    if label:
        if lpos is None:  # midpoint of longest segment
            segs=list(zip(pts,pts[1:])); p,r=max(segs,key=lambda s:abs(s[0][0]-s[1][0])+abs(s[0][1]-s[1][1]))
            lpos=((p[0]+r[0])/2,(p[1]+r[1])/2)
        w=len(label)*5.3+6
        svg_fg.append(f'<rect x="{lpos[0]-w/2}" y="{lpos[1]-7}" width="{w}" height="13" fill="#ffffff"/>')
        svg_fg.append(f'<text x="{lpos[0]}" y="{lpos[1]+3.5}" font-size="10" text-anchor="middle" fill="{color}">{esc(label)}</text>')
R=lambda t,f="":[(t,f)]
PASS=dict(fill="#EEF1F5",stroke="#666666",size=11.5)
SX,SW,G,SH=20,138,13,62
cxs=[SX+k*(SW+G)+SW/2 for k in range(5)]
# input pass (above, outside the frame)
CV=box([R("ConvertTritonToTritonGPU")],cxs[0]-85,0,170,26,**PASS)
# TTGIR frame
FY=40; FH=62+216+40+40+12-40
fr=box([R("")],8,FY,774,FH,fill="none",stroke="#888888",dashed=True,layer=svg_bg)
box([R("TTGIR pipeline","i")],572,FY+FH-50,200,16,fill="none",stroke="none",align="right",color="#555555",size=11)
# target (outside, top right)
cx3,cx4=cxs[3],cxs[4]; mx=(cx3+cx4)/2
D=box([[("Target","b"),(": X = #XCDs","")],[("KFD topology","i,sm")]],mx-75,0,150,32,fill="#FAEBB5",stroke="#666666",size=11)
# the pass
PX,PY,PW,PH=14,62,762,216
P=box([[("TritonAMDGPU XCD Placement","b"),("  ",""),("tritonamdgpu-xcd-placement","m,sm")]],PX,PY,PW,PH,sw=2,align="left",valign="top",size=12,layer=svg_bg,extra="spacingLeft=150;")
# move title right of the input arrow in svg
svg_bg[-1]=svg_bg[-1].replace(f'x="{PX+10}"',f'x="{cxs[0]+14}"')
CY=PY+96
st=[("Independence","Check",[("no inter-program waits","i,sm")]),
    ("PID Digit","Decomposition",[("pid = Σ d","i,sm"),("j","i,s"),(" B","i,sm"),("j","i,s")]),
    ("Reuse-Set","Analysis",[("shared digits D(L)","i,sm")]),
    ("Mapping","Selection",[("π: id | chunk | reorder","i,sm")]),
    ("Bijective PID","Rewrite",[("emit π in IR","i,sm")])]
S=[box([R(a,"b"),R(b,"b"),c],SX+k*(SW+G),CY-SH/2,SW,SH,fill="#D6E4F5",size=12) for k,(a,b,c) in enumerate(st)]
edge(CV,S[0],[(cxs[0],26),(cxs[0],CY-SH/2)],"TTGIR",lpos=(cxs[0],FY+4))
for k,l in enumerate(["legal","digit chain","shared loads","mapping π"]):
    x0=SX+k*(SW+G)+SW
    edge(S[k],S[k+1],[(x0,CY),(x0+G,CY)])
    svg_fg.append(f'<text x="{x0+G/2}" y="{CY-SH/2-6}" font-size="10.5" text-anchor="middle" font-style="italic">{esc(l)}</text>')
    cells.append(f'<mxCell id="l{k}" value="{esc(l)}" style="{F}fontSize=10.5;fontStyle=2;text;align=center;strokeColor=none;fillColor=none;" vertex="1" parent="1"><mxGeometry x="{x0+G/2-40}" y="{CY-SH/2-18}" width="80" height="14" as="geometry"/></mxCell>')
edge(D,S[3],[(mx-30,32),(mx-30,CY-SH/2-22),(cx3,CY-SH/2-22),(cx3,CY-SH/2)])
edge(D,S[4],[(mx+30,32),(mx+30,CY-SH/2-22),(cx4,CY-SH/2-22),(cx4,CY-SH/2)])
UW=3*(SW+G)+SW; UY=CY+SH/2+42
U=box([[("kernel unchanged","i"),(" (decision kept in ",""),("amdgpu.xcd_placement","m,sm"),(")","")]],SX,UY,UW,28,stroke="#666666",dashed=True,rounded=True,color="#333333",size=11)
for k,l in enumerate(["skip","keep","keep","identity"]):
    edge(S[k],U,[(cxs[k],CY+SH/2),(cxs[k],UY)],l,dashed=True,color="#555555",lpos=(cxs[k],(CY+SH/2+UY)/2))
# downstream row inside the frame
RY=PY+PH+40; RH=40; RC=RY+RH/2
xs=[(20,"Coalesce",None),(150,"Accelerate","Matmul"),(330,"Stream","Pipeliner"),(460,"ConvertTo","BufferOps")]
DS=[box([R(a)]+([R(b)] if b else []),x,RY,100,RH,**PASS) for x,a,b in xs]
edge(DS[0],DS[1],[(120,RC),(150,RC)])
svg_fg.append(f'<path d="M250,{RC} L272,{RC}" stroke="#000"/><text x="290" y="{RC+4}" font-size="12" text-anchor="middle">· · ·</text><path d="M308,{RC} L330,{RC}" stroke="#000" marker-end="url(#ah)"/>')
cells.append(f'<mxCell id="dots" value="· · ·" style="{F}fontSize=12;text;align=center;verticalAlign=middle;strokeColor=none;fillColor=none;" vertex="1" parent="1"><mxGeometry x="270" y="{RC-10}" width="40" height="20" as="geometry"/></mxCell>')
edge(DS[2],DS[3],[(430,RC),(460,RC)])
LL=box([R("LLVM IR")],796,RY,58,RH,**PASS)
edge(DS[3],LL,[(560,RC),(796,RC)],"",)
# pass output: S5 bottom -> down -> left channel -> Coalesce top
chy=PY+PH+20
edge(S[4],DS[0],[(cxs[4],CY+SH/2),(cxs[4],chy),(70,chy),(70,RY)])
edge(U,S[4],[(SX+UW,UY+14),(cxs[4],UY+14)],"",dashed=True,color="#555555")
H=RY+RH+20; W=860
open("fig_pass.drawio","w").write(f'<mxfile host="drawio"><diagram id="pass" name="fig_pass"><mxGraphModel dx="1000" dy="600" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="0" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'+"".join(cells)+'</root></mxGraphModel></diagram></mxfile>\n')
open("fig_pass.svg","w").write(f'<svg xmlns="http://www.w3.org/2000/svg" xml:space="preserve" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica, Arial, Liberation Sans, sans-serif"><rect width="{W}" height="{H}" fill="#fff"/><defs><marker id="ah" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#333"/></marker></defs>'+"\n".join(svg_bg+svg_fg)+'</svg>\n')
