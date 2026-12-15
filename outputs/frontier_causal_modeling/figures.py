"""Static learning-curve figures from the independently scored table."""
import json
from pathlib import Path
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String, Rect, Line, Circle
from reportlab.graphics import renderSVG
from reportlab.lib.colors import HexColor
import math
import subprocess
root=Path(__file__).resolve().parent
rows=json.loads((root/'evaluation/learning_curves.json').read_bytes())
d=Drawing(990,406)
d.add(Rect(0,0,990,406,fillColor=HexColor('#ffffff'),strokeColor=None))
def text(x,y,name,size=11,font='Helvetica',color='#243648'):
    d.add(String(x,y,name,fontName=font,fontSize=size,fillColor=HexColor(color)))
text(24,373,'How much did extra physical training change prediction?',21,'Helvetica-Bold')
text(24,351,'30 held-out layouts   /   Same 12 initial trials   /   Lower is better on all three axes',12)
colors={'A':'#61758e','B':'#107b68','C':'#cd6440','D':'#4954b6','Human':'#212327'}
names=['A   Data + random','B   Data + designed','C   Teacher + random','D   Teacher + designed','Fixed physics']
for x,(key,ink),name in zip((25,204,392,588,815),colors.items(),names):
    d.add(Line(x,320,x+20,320,strokeColor=HexColor(ink),strokeWidth=2.4,strokeDashArray=[4,3] if key=='Human' else None))
    text(x+26,316,name,11)
for idx,(panel,metric,heading,unit) in enumerate([
        ('all','brier','Outcome prediction','Brier score, 4 plans per scene'),
        ('single','effect_mae','Correction effect','Mean absolute error, 2 single fixes'),
        ('single','regret','Decision regret','Lost binary success vs best option')]):
    x0=52+idx*323
    text(x0-24,275,heading,15,'Helvetica-Bold')
    text(x0-24,256,unit,11)
    vals={(r['group'],r['budget']):r[metric] for r in rows if r['panel']==panel and r['group'] in colors}
    series=[]
    for key in colors:
        if key=='Human':
            series.append([(0,vals[key,0]),(48,vals[key,0])])
        else:
            series.append([(n,vals['A' if key in 'AB' else 'C',0] if n==0 else vals[key,n]) for n in [0,12,24,48]])
    ymax=math.ceil(max(v for path in series for n,v in path)*1.13*10)/10
    p=LinePlot();p.x=x0;p.y=66;p.width=255;p.height=158;p.data=series;p.joinedLines=1
    for i,key in enumerate(colors):
        p.lines[i].strokeColor=HexColor(colors[key]);p.lines[i].strokeWidth=1.9
        if key=='Human':p.lines[i].strokeDashArray=[5,4]
    p.xValueAxis.valueMin=0;p.xValueAxis.valueMax=48;p.xValueAxis.valueSteps=[0,12,24,48]
    p.yValueAxis.valueMin=0;p.yValueAxis.valueMax=ymax;p.yValueAxis.valueStep=ymax/4
    p.yValueAxis.labelTextFormat='%.2f'
    for axis in (p.xValueAxis,p.yValueAxis):
        axis.labels.fontSize=10;axis.strokeColor=HexColor('#91a2ac')
    p.yValueAxis.visibleGrid=1;p.yValueAxis.gridStrokeColor=HexColor('#e5ebef')
    d.add(p)
    for key,points in zip(colors,series):
        if key!='Human':
            for n,v in points:d.add(Circle(x0+n/48*255,66+v/ymax*158,3.2,fillColor=HexColor(colors[key]),strokeColor=None))
text(350,13,'Additional physical rollouts per training design',12)
file=root/'evaluation/learning.svg'
renderSVG.drawToFile(d,str(file))
subprocess.run(['rsvg-convert','-z','1.65','-o',str(file.with_suffix('.png')),str(file)],check=True)
