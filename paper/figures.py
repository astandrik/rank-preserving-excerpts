"""Vector figures from reviewed numeric outputs. Rebuild with ReportLab."""
from pathlib import Path
import json,math,sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor,Color,white
P=Path(__file__).resolve().parent
R=P.parent/'results';A=P/'src'
def read(k):return json.loads((R/k).read_text())
ink='#183849';teal='#00695F';gray='#586A72';light='#C8D5D8';red='#AF4320';tint='#E8F4F1'
def text(c,x,y,t,sz=9,bold=False,color=ink,align='left'):
    c.setFillColor(HexColor(color));c.setFont('Helvetica-Bold' if bold else 'Helvetica',sz)
    {'left':c.drawString,'center':c.drawCentredString,'right':c.drawRightString}[align](x,y,str(t))
def line(c,x0,y0,x1,y1,color=light,w=.6):
    c.setLineWidth(w);c.setStrokeColor(HexColor(color));c.line(x0,y0,x1,y1)
def fig(name,w,h):
    c=Canvas(str(A/(name+'.pdf')),pagesize=(w,h),invariant=1)
    c.setCreator('Research figures');c.setAuthor('Anton Standrik');c.setTitle(name);return c
def page():
    q=read('example.json')
    c=fig('localization',490,213)
    panels=[('order','A   Minimum ordered cost'),('expand','B   Safe re-expansion'),('exact','C   Fixed original scores')]
    scale=4.25;ht=31*scale;wd=24*scale
    mn=min(min(z)for z in q['grid']);mx=max(max(z)for z in q['grid'])
    for i,(key,label)in enumerate(panels):
        xc=82+i*163;x=xc-wd/2;y=46
        text(c,xc,197,label,10,True,ink,'center')
        item=q['arms'][key];t,b,l,r=item['crop']
        for u,row in enumerate(q['grid']):
            for j,v in enumerate(row):
                active=t<=u<=b and l<=j<=r
                z=(v-mn)/(mx-mn)
                shade=.06+.55*z
                col=(.02,.51,.45) if active else (.28,.41,.47)
                if active:shade+=.22
                c.setFillColor(Color(*(1-(1-v)*shade for v in col)))
                c.rect(x+j*scale+.12,y+(30-u)*scale+.12,scale-.24,scale-.24,fill=1,stroke=0)
        c.setLineWidth(.4);c.setStrokeColor(HexColor('#90A2A9'));c.rect(x,y,wd,ht,fill=0,stroke=1)
        c.setStrokeColor(HexColor(teal));c.setLineWidth(1.4)
        c.rect(x+l*scale,y+(30-b)*scale,(r-l+1)*scale,(b-t+1)*scale)
        a,e,p,k=q['gold']
        c.setStrokeColor(HexColor(red));c.setDash(3,1.45)
        c.rect(x+p*wd/1700,y+(2200-e)*ht/2200,(k-p)*wd/1700,(e-a)*ht/2200)
        c.setDash()
        if i==0:
            cx=x+(l+.5)*scale;cy=y+(30-t+.5)*scale
            c.setFillColor(HexColor(teal));c.circle(cx,cy,2.1,fill=1,stroke=0)
            c.setLineWidth(.8);c.circle(cx,cy,5.0,fill=0,stroke=1)
        text(c,xc,29,f'{item["cells"][0]} of 744 cells',10,True,teal,'center')
        text(c,xc,15,'Leader %.3f   /   Next %.3f'%tuple(item['score'][:2]),9,False,gray,'center')
    for x in [163,326]:line(c,x,15,x,199,'#D4DEDD')
    c.showPage();c.save()
def costs():
    c=fig('certification',490,185)
    q=read('qa/trace-first.json')[0];rows=read('qa/certificates.json')
    text(c,0,173,'A   One adaptive search',10.5,True)
    text(c,0,159,'Reader pieces in the cheapest ordered list',9,False,gray)
    x0=31;y0=27;W=183;H=114
    x=lambda k:x0+k/60*W
    y=lambda v:y0+(v-200)/1100*H
    for t in (200,500,800,1100,1300):
        line(c,x(0),y(t),x(60),y(t),'#DBE3E4')
        text(c,x(0)-6,y(t)-3,t,8,False,gray,'right')
    for t in [0,15,30,45,60]:
        text(c,x(t),14,t,8,False,gray,'center')
    line(c,x(0),y0,x(60),y0,gray);line(c,x(0),y0,x(0),y(1300),gray)
    for which,color in [(2,ink),(1,teal)]:
        p=q['opened'];prev=p[0]
        for v in p[1:]:
            line(c,x(prev[0]),y(prev[which]),x(v[0]),y(prev[which]),color,1.55)
            line(c,x(v[0]),y(prev[which]),x(v[0]),y(v[which]),color,1.55)
            prev=v
    text(c,x(3),y(1050),'Available',8.5,True,ink)
    text(c,x(27),y(305),'Optimistic',8.5,True,teal)
    last=q['opened'][-1]
    c.setFillColor(HexColor(red));c.circle(x(last[0]),y(last[1]),2.6,fill=1,stroke=0)
    text(c,x(last[0])+4,y(last[1])-3,'751',8.5,True,red)
    text(c,x0+W/2,1,'Scores revealed',9,False,ink,'center')
    text(c,257,173,'B   Initial 48 questions',10.5,True)
    text(c,257,159,'Score calls as a fraction of exhaustive evaluation',9,False,gray)
    x1=283;w=198
    yy=lambda r:27+110*r
    for t in [0,.25,.5,.75,1]:
        line(c,x1,yy(t),x1+w,yy(t),'#DBE3E4')
        text(c,x1-6,yy(t)-2.7,'%.0f%%'%(100*t),8,False,gray,'right')
    k=0
    for row in sorted(rows,key=lambda r:r['cert']['opt']/r['exhaustive']):
        a=row['cert']['opt']/row['exhaustive'];b=row['methods']['path']['calls']/row['exhaustive']
        xx=x1+w*(k+.5)/len(rows);k+=1
        line(c,xx,yy(a),xx,yy(b),red,1.1)
        c.setFillColor(HexColor(red));c.circle(xx,yy(b),1.35,fill=1,stroke=0)
        c.setFillColor(HexColor(teal));c.circle(xx,yy(a),1.35,fill=1,stroke=0)
    line(c,x1,27,x1+w,27,gray);line(c,x1,27,x1,137,gray)
    text(c,x1,146,'Minimum certificate',8.2,True,teal)
    text(c,x1+104,146,'Adaptive search',8.2,True,red)
    text(c,x1+w/2,10,'Questions sorted by certificate fraction',8.8,False,ink,'center')
    c.showPage();c.save()
def contrasts():
    c=fig('effects',490,150)
    v=read('qa/effect.json')['feasible']['contrasts']
    a=[('protect-matched','Same cost, whole prefix'),('protect-score_match','Same cost, maximize score'),('protect-score_cap','Cap, maximize score'),('protect-minimum','Shortest ordered list'),('protect-full','All ten intact'),('protect-drop','Shorter list, intact')]
    text(c,0,137,'Comparison policy',9.5,True)
    text(c,151,137,'Protected minus comparison, F1 points',9.5,True)
    text(c,490,137,'Estimate [95% interval]',9,True,ink,'right')
    x=lambda val:151+(val+12)*210/28
    for xx in [-10,-5,0,5,10,15]:
        line(c,x(xx),19,x(xx),128,ink if xx==0 else '#D6E0E0',.9 if xx==0 else .6)
        text(c,x(xx),6,str(xx),8,False,gray,'center')
    for i,(k,l)in enumerate(a):
        val=v[k]['f1'];a,b=[w*100 for w in val['ci95']];mid=val['mean']*100
        y=119-i*18
        color=teal if i==0 else ink
        text(c,0,y-3,l,9.2,i==0,color)
        line(c,x(a),y,x(b),y,color,1.2);line(c,x(a),y-2,x(a),y+2,color);line(c,x(b),y-2,x(b),y+2,color)
        c.setFillColor(HexColor(color));c.circle(x(mid),y,2.7,fill=1,stroke=0)
        text(c,490,y-3,f'{mid:+.2f}  [{a:+.2f}, {b:+.2f}]',9.1,i==0,color,'right')
    c.showPage();c.save()
if __name__=='__main__':page();costs();contrasts()
