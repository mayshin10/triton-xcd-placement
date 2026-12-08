from html import escape as e
FONT='Linux Biolinum O, Linux Biolinum, Helvetica, Arial, sans-serif'
def sub(s):
    s=e(s)
    for v in ("r0","d0"):
        s=s.replace(v, v[0]+'<tspan font-size="10" baseline-shift="sub">0</tspan>')
    return s
# spine: (section, lines, exit label, leaf, examples)
Q=[("§3.6",["programs may wait","on each other?"],"yes","skip",["spin lock,","persistent kernel"],False),
   ("§3.1",["digit boundaries","orderable?"],"no","keep",["(none observed)"],False),
   ("§3.2",["shared load in","innermost loop?"],"no","keep",["head-packed decode,","element-wise, softmax"],False),
   ("§3.3",["sharers already","consecutive?"],"no","reorder + chunks",["decode, vLLM order"],True),
   ("§3.4",["(X−1) / r0 ≥ 0.1 ?"],"no","identity",["prefill, r0 ≥ 64"],False)]
cont=["no","yes","yes","yes","yes"]
W=1000; H=206; NW=136; NH=48; X0=46; GAP=26; SY=26; LY=112; LH=30; LW=136
ink="#000"; sw=1.1
o=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FONT}" fill="{ink}">',
   f'<rect width="{W}" height="{H}" fill="#fff"/>',
   '<defs><marker id="a" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0L10,5L0,10z"/></marker></defs>']
cy=SY+NH/2
o.append(f'<text x="2" y="{cy-6}" font-size="13" font-style="italic">kernel</text>')
o.append(f'<line x1="2" y1="{cy}" x2="{X0-1}" y2="{cy}" stroke="{ink}" stroke-width="{sw}" marker-end="url(#a)"/>')
def leaf(cx,y,txt,remap,ex):
    w=LW
    fill="#d9d9d9" if remap else "#fff"
    o.append(f'<rect x="{cx-w/2}" y="{y}" width="{w}" height="{LH}" rx="{LH/2}" fill="{fill}" stroke="{ink}" stroke-width="{sw}"/>')
    o.append(f'<text x="{cx}" y="{y+LH/2+5}" font-size="15" text-anchor="middle" font-weight="{700 if remap else 400}">{e(txt)}</text>')
    for k,s in enumerate(ex):
        o.append(f'<text x="{cx}" y="{y+LH+18+k*15}" font-size="13" font-style="italic" text-anchor="middle" fill="#333">{sub(s)}</text>')
for i,(sec,lines,lab,lt,ex,remap) in enumerate(Q):
    x=X0+i*(NW+GAP); cx=x+NW/2
    o.append(f'<rect x="{x}" y="{SY}" width="{NW}" height="{NH}" fill="#fff" stroke="{ink}" stroke-width="{sw}"/>')
    o.append(f'<text x="{x+NW}" y="{SY-6}" font-size="12" text-anchor="end" fill="#555">{sec}</text>')
    o.append(f'<text x="{x+4}" y="{SY-6}" font-size="12" fill="#555">Q{i+1}</text>')
    n=len(lines)
    for k,s in enumerate(lines):
        y=cy+5+(k-(n-1)/2)*17
        o.append(f'<text x="{cx}" y="{y}" font-size="15" text-anchor="middle">{sub(s)}</text>')
    o.append(f'<line x1="{cx}" y1="{SY+NH}" x2="{cx}" y2="{LY-1}" stroke="{ink}" stroke-width="{sw}" marker-end="url(#a)"/>')
    o.append(f'<text x="{cx+5}" y="{(SY+NH+LY)/2+5}" font-size="13" font-style="italic">{lab}</text>')
    leaf(cx,LY,lt,remap,ex)
    nx=x+NW
    o.append(f'<line x1="{nx}" y1="{cy}" x2="{nx+GAP-1}" y2="{cy}" stroke="{ink}" stroke-width="{sw}" marker-end="url(#a)"/>')
    o.append(f'<text x="{nx+GAP/2}" y="{cy-5}" font-size="13" font-style="italic" text-anchor="middle">{cont[i]}</text>')
# final outcome on the spine
x=X0+5*(NW+GAP); cx=x+LW/2
o.append(f'<rect x="{x}" y="{cy-LH/2}" width="{LW}" height="{LH}" rx="{LH/2}" fill="#d9d9d9" stroke="{ink}" stroke-width="{sw}"/>')
o.append(f'<text x="{cx}" y="{cy+5}" font-size="15" text-anchor="middle" font-weight="700">chunks</text>')
for k,s in enumerate(["GEMM,","decode, head-inner order,","prefill, r0 ≤ 50"]):
    o.append(f'<text x="{cx}" y="{cy+LH/2+18+k*15}" font-size="13" font-style="italic" text-anchor="middle" fill="#333">{sub(s)}</text>')
o.append('</svg>')
open("fig_decision.svg","w").write("\n".join(o))
print("right edge", x+LW)
