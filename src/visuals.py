"""Generate MOSAIC plates from the frozen design or from fully sealed, revealed results.

Run from repository root with .venv/bin/python -m src.visuals design or all.
No model loading, sampling, or requests to external services.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import tempfile
import datetime
import itertools

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Circle
import numpy as np
from PIL import Image, ImageOps
import pymupdf as pdf

INK, GREEN, ORANGE = '#122F2D', '#006D5F', '#D4461B'
PAPER, RULE, MUTED = '#F5F0E8', '#B4C0B9', '#465F5C'
COPY, DARKORANGE = '#27433F', '#A63815'
NEUTRAL = '#FCFAF6'
# Symmetric zero location for positive and negative values.
DIVERGE = LinearSegmentedColormap.from_list('rho', [DARKORANGE,'#EAA582',NEUTRAL,'#70B9A6','#005040'], N=513)
SANS, SERIF = 'Arial','Georgia'
for family,fallback in [(SANS,'DejaVu Sans'),(SERIF,'DejaVu Serif')]:
    try: font_manager.findfont(family,fallback_to_default=False)
    except ValueError:
        if family==SANS:SANS=fallback
        else:SERIF=fallback
mpl.rcParams.update({'font.family':SANS,'pdf.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'MOSAIC',
                     'axes.unicode_minus':True,'figure.max_open_warning':0})
os.environ.setdefault('SOURCE_DATE_EPOCH','1797552000')

FIG, QA = Path('figures/scientific'),Path('reproducibility/visual-review')
OUTPUTS=[]
WARNINGS=[]
NAMES=['design','matching','pairs','chance','extension','performance','signature']

def read(p):
    return json.loads(Path(p).read_bytes())

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(test,msg):
    if not test: raise ValueError(msg)

def publish(p,b):
    """Allow byte-identical replay. Never overwrite an earlier differing artifact."""
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        check(p.read_bytes()==b,f'Existing artifact differs: {p}. Move the earlier version aside before regenerating.')
    else:
        with tempfile.NamedTemporaryFile(dir=p.parent) as tmp:
            tmp.write(b);tmp.flush();os.fsync(tmp.fileno())
            os.link(tmp.name,p)
    OUTPUTS.append(p)

def load_design():
    panel=read('metadata/panel.json')
    jobs=read('manifests/experiment.json')['jobs']
    check(len(panel)==12 and [d['pair'] for d in panel]==[i//2+1 for i in range(12)],'Pair order')
    check(len({d['concentration'] for d in panel})==1,'Dose')
    check(len(jobs)==72 and {(j['drug'],j['source'],j['seed']) for j in jobs}==
          set(itertools.product([d['name'] for d in panel],range(3),[101,202])),'Design mismatch')
    return panel

class Plate:
    """Absolute typographic coordinates. Header and source line stay independent of data marks."""
    def __init__(self,index,title=None):
        self.h=735
        self.k=(self.h-190)/710
        self.f=plt.figure(figsize=(10,self.h/72),dpi=144,facecolor=PAPER)
        self.a=self.f.add_axes([0,0,1,1],xlim=(0,720),ylim=(self.h,0))
        self.a.set_axis_off()
        self.id=f"paper-{index}"
        self.labels=[]
        self.t(40,38,'MOSAIC',18,True,GREEN)
        self.t(680,38,f'CellGemma     /     Fig. {index}',15,True,MUTED,'right')
        self.line(40,61,680,61,INK,1)
        if title:self.t(39,103,title,38,False,INK,serif=True,width=645)
        self.line(40,self.h-60,680,self.h-60,RULE)
        self.t(40,self.h-34,'Michał Babula',14,True,MUTED)
        self.t(680,self.h-34,'Tahoe-100M   /   Arc Institute PIE',14,False,MUTED,'right')

    def y(self,v):return 130+(v-130)*self.k
    def t(self,x,y,text,sz=20,bold=False,c=INK,ha='left',serif=False,width=None,**kw):
        text=str(text)
        lab=self.a.text(x,y,text,ha=ha,va='center',color=c,fontsize=sz,weight='bold' if bold else 'normal',
                        family=SERIF if serif else SANS,linespacing=1.18,**kw)
        if width:
            w=lab.get_window_extent(self.f.canvas.get_renderer()).width*72/self.f.dpi
            if w>width:
                lab.set_fontsize(sz*width/w*.99)
        self.labels.append(lab)
        return lab

    def b(self,x,y,text,sz=20,*args,**kw):
        return self.t(x,self.y(y),text,sz*.865,*args,**kw)

    def line(self,x,y,X,Y,c=RULE,w=.8,**kw):
        self.a.plot([x,X],[y,Y],color=c,lw=w,solid_capstyle='butt',**kw)

    def rule(self,y,c=RULE,w=.8):
        self.line(40,self.y(y),680,self.y(y),c,w)

    def rect(self,x,y,w,h,fc,ec='none',lw=0,**kw):
        self.a.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,**kw))

    def verify(self):
        self.f.canvas.draw()
        renderer=self.f.canvas.get_renderer()
        bxs=[]
        for lab in self.labels:
            box=lab.get_window_extent(renderer)
            check(box.x0>0 and box.y0>0 and box.x1<renderer.width and box.y1<renderer.height,
                  f'{self.id} text clipped: {lab.get_text()}')
            if lab.get_fontsize()<11:
                WARNINGS.append([self.id,'small type',lab.get_text()])
            if lab.get_rotation()==0:
                for other,name in bxs:
                    if box.padded(-1).overlaps(other.padded(-1)):
                        WARNINGS.append([self.id,'check type collision',name,lab.get_text()])
                bxs.append((box,lab.get_text()))

    def save(self,num):
        import io
        self.verify()
        base=FIG/f'{num:02d}-{NAMES[num-1]}'
        for ext in ('svg','pdf','png'):
            b=io.BytesIO()
            self.f.savefig(b,format=ext,dpi=320,metadata={'Creator':'MOSAIC Research'})
            publish(base.with_suffix('.'+ext),b.getvalue())

    def close(self):plt.close(self.f)

def design(panel):
    p=Plate(1,'The blind drug challenge')
    dose=panel[0]['concentration']
    p.b(40,167,'12 drugs in 6 pairs',31,False,GREEN,serif=True)
    p.b(680,167,f'A549 cells at {dose:g} µM',20,True,MUTED,'right')
    for x,label in [(40,'Inhibitor class'),(274,'Drug A'),(487,'Drug B')]:
        p.b(x,221,label,17,True,MUTED)
    p.rule(241,INK,1)
    for i,(a,b) in enumerate(zip(panel[::2],panel[1::2])):
        y=267+i*52
        p.b(40,y,a['group'],21,True,GREEN)
        p.b(274,y,a['name'],22)
        p.b(487,y,b['name'],22)
        p.rule(y+26)
    for i,(label,body) in enumerate([
        ('Mask','Replace the names on 12 measured gene-expression\nprofiles with anonymous IDs.'),
        ('Predict','Run CellGemma on one Mac Studio with three starting\nprofiles and two sampling seeds per drug.'),
        ('Match','Rank the 12 measured profiles for each prediction.\nCount a hit only for a unique, correct first choice.')]):
        y=607+90*i
        p.b(40,y-13,label,25,False,GREEN,serif=True)
        p.b(168,y,body,19,False,COPY,width=510)
    return p

def sheet(files,name,width=380,cols=3):
    from io import BytesIO
    thumbs=[]
    for f in files:
        if isinstance(f,Image.Image):img=f
        else:img=Image.open(f)
        thumbs.append(ImageOps.contain(img.convert('RGB'),(width,round(width*1.25))))
    step=max(i.height for i in thumbs)+12
    s=Image.new('RGB',((width+12)*cols+12,math.ceil(len(thumbs)/cols)*step+12),'#cad2ce')
    for i,img in enumerate(thumbs):
        s.paste(img,((i%cols)*(width+12)+12,i//cols*step+12))
    buf=BytesIO();s.save(buf,format='PNG');publish(QA/(name+'.png'),buf.getvalue())

def first():
    panel=load_design()
    p=design(panel);p.save(1);p.close()
    sheet([FIG/'01-design.png'],'design',640,1)

def load_results(panel):
    """No label access until statistical analysis has sealed both blinded matrices and revealed outputs."""
    from src.statistics_pipeline import check_digests, reveal_order, SEAL, REPORT, KEY, MEASURED
    check_digests(REPORT);check_digests(SEAL)
    p=read('results/primary_8192.json');e=read('results/extended_12000.json');d=read('results/comparison.json')
    for r,cut in [(p,8192),(e,12000)]:
        check(r['cutoff']==cut and r['drugs']==[a['name'] for a in panel],'Label mismatch')
        m=np.asarray(r['matrix'],float)
        check(m.shape==(12,12) and len(r['jobs'])==72,'Dimension mismatch')
        check(sum(j['eligible'] for j in r['jobs'])==r['qc']['passed'],'QC summary')
        check(sum(r['permutation']['counts'])==math.factorial(12),'Permutation total')
        check(sum(r['within_class']['counts'])==64,'Within-class total')
        hits=[]
        for row,values in zip(r['rows'],m):
            if np.isfinite(values).all():
                idx=int(np.argmax(values))
                unique=np.sum(values>=values[idx]-1e-12)==1
                choice=r['drugs'][idx] if unique else None
                check(row['choice']==choice,'Inconsistent first choice')
                hits.append(choice==row['drug'])
            else:
                check(np.isnan(values).all() and row['status']=='unscorable','Invalid missingness')
        check(sum(hits)==r['correct'] and len(hits)*12==r['independently_checked_cells'],'Inconsistent main result')
        for i,q in enumerate(r['pairs']):
            a=2*i;b=a+1
            g=m[a,a]+m[b,b];s=m[a,b]+m[b,a]
            if np.isfinite(g-s):
                np.testing.assert_allclose([g,s,g-s],[q['correct_score'],q['swapped_score'],q['margin']],rtol=0,atol=1e-12)
            else:check(q['status']=='missing','Missing pair')
    check(d['recovered']==sum(j['eligible'] and j['tokens']>8192 for j in e['jobs']),'Recovery count')
    with np.load(MEASURED) as archive:
        order=reveal_order(p['drugs'],archive['ids'].tolist(),read(KEY))
        y=archive['values'][order].astype(float)
        genes=archive['genes']
    return p,e,d,genes,y

def extent(x):
    finite=np.asarray(x,float);finite=finite[np.isfinite(finite)]
    peak=np.max(np.abs(finite),initial=0.)
    if not peak:return 1.
    unit=10**math.floor(math.log10(peak))
    return math.ceil(peak/unit*2)*unit/2

def signed(v):
    if not v:return '0'
    return f'{v:+.3g}'.replace('-','−')

def score(v):
    if v is None:return '—'
    return f'{v:.4f}'.replace('-','−')

def time_str(seconds):
    if seconds is None:return 'n/a'
    if seconds==0:return '0 s'
    if seconds<90:return f'{seconds:.1f} s'
    if seconds<3600:return f'{seconds/60:.1f} min'
    return f'{seconds/3600:.2f} h'

def matrix(p,r,fraction=1,highlight=True):
    """Keep row and column order identical. The green/orange scale is signed correlation."""
    z=np.asarray(r['matrix'],float)
    lim=extent(z)
    x0=235
    y0=p.y(267)
    w=435/12;h=423*p.k/12
    p.b(40,207,'Predicted drug',17,True,MUTED)
    p.b(x0,207,'Measured drug, by row number',17,True,MUTED)
    for i,drug in enumerate(r['drugs']):
        tag=f'{i+1:02d}'
        cy=y0+h*(i+.5)
        p.t(40,cy,tag,13,True,GREEN)
        p.t(76,cy,drug,17,width=151)
        p.b(x0+w*(i+.5),246,tag,16,True,GREEN,'center')
        if i>=math.ceil(fraction*12):continue
        row=r['rows'][i]
        if row['status']=='unscorable':
            p.rect(x0,y0+h*i,12*w,h,'#E1E4DE',PAPER,1)
            p.t(x0+6*w,cy,'Unscorable',13,False,MUTED,'center',bbox=dict(facecolor='#E1E4DE',edgecolor='none',pad=1.5))
            continue
        for j,rho in enumerate(z[i]):
            x=x0+w*j;y=y0+h*i
            color=DIVERGE(float(.5+.5*rho/lim))
            contrast=NEUTRAL if np.dot(color[:3],[.2126,.7152,.0722])<.52 else INK
            p.rect(x,y,w,h,color,PAPER,.75)
            if i==j:p.rect(x+2,y+2,w-4,h-4,'none',contrast,1.8)
            if highlight and row['choice']==r['drugs'][j]:
                p.a.add_patch(Circle((x+w/2,cy),h*.16,color=contrast))
    for k in range(2,12,2):
        p.line(40,y0+h*k,x0+12*w,y0+h*k,INK,.9)
        p.line(x0+w*k,y0,x0+w*k,y0+h*12,INK,.9)
    p.b(40,727,'Spearman ρ',17,True)
    p.a.imshow(np.linspace(0,1,513)[None,:],cmap=DIVERGE,extent=(230,670,p.y(732),p.y(719)),aspect='auto',interpolation='nearest')
    for x,label in [(230,signed(-lim)),(450,'0'),(670,signed(lim))]:
        p.b(x,753,label,16,False,MUTED,'left' if x==230 else 'right' if x==670 else 'center')
    p.b(40,785,'Outline = same drug. Dot = unique best match. Lines separate pairs.',17,False,COPY,width=640)
    p.b(40,812,f"{r['unscorable']} unscorable rows and {r['ambiguous']} ties count as unmatched.",17,False,COPY,width=640)

def matching(r):
    p=Plate(2,f"{r['correct']} of 12 drugs matched")
    p.b(40,157,f"8,192-token cutoff across {r['genes']:,} genes",21,False,GREEN)
    matrix(p,r)
    return p

def pairs(panel,r):
    matches=sum(q['status']=='correct' for q in r['pairs'])
    p=Plate(3,'Can the model tell similar drugs apart?')
    p.b(40,165,f'{matches} of 6 pairs favored the correct assignment',24,True,GREEN,width=635)
    p.b(40,205,'The margin is the correct score minus the swapped score.',18,False,MUTED)
    zero=535;half=132
    for x,title,align in [(40,'Drug pair','left'),(265,'Correct','right'),(367,'Swapped','right'),(zero,'Margin','center')]:
        p.b(x,260,title,17,True,MUTED,align)
    p.rule(281,INK,1)
    lim=extent([q['margin'] for q in r['pairs']])
    p.line(zero,p.y(281),zero,p.y(689),INK,1.1)
    for i,q in enumerate(r['pairs']):
        y=315+68*i
        p.b(40,y,q['a']+'\n'+q['b'],17.5,False,INK,width=136)
        p.b(265,y,score(q['correct_score']),17,False,INK,'right',width=83)
        p.b(367,y,score(q['swapped_score']),17,False,INK,'right',width=83)
        if q['status'] in ['tie','missing']:
            p.b(zero+12,y,'Tie' if q['status']=='tie' else 'Missing',17,True,MUTED)
        else:
            c=GREEN if q['margin']>0 else DARKORANGE
            dx=half*q['margin']/lim
            p.line(zero,p.y(y+11),zero+dx,p.y(y+11),c,5.5)
            p.a.add_patch(Circle((zero+dx,p.y(y+11)),3.5,color=c))
            p.b(zero+(9 if dx>0 else -9),y-13,signed(q['margin']),15,True,c,'left' if dx>0 else 'right')
        p.rule(y+34)
    for x,txt in [(zero-half,signed(-lim)),(zero,'0'),(zero+half,signed(lim))]:
        p.b(x,712,txt,15,False,MUTED,'left' if x<zero else 'right' if x>zero else 'center')
    n=sum(q['status']=='missing' for q in r['pairs'])
    p.b(40,762,'Each score adds two Spearman correlations. Positive margins favor\nthe true labels. A missing prediction prevents a pair comparison.',18,False,COPY,width=640)
    p.b(40,811,f'Exploratory analysis at 8,192 tokens. Missing pairs total {n} of 6.',16,False,MUTED,width=640)
    return p

def chance(r):
    p=Plate(4,'How often would chance do as well?')
    perm=r['permutation']
    p.b(40,169,f"{r['correct']} correct matches",29,False,GREEN,serif=True)
    p.b(680,169,f"Chance average  {perm['expected']:.2f}",21,True,INK,'right')
    p.b(40,226,'Share of all 479,001,600 label assignments',19,True,MUTED)
    probs=np.array(perm['counts'])/math.factorial(12)
    high=math.ceil(max(probs)*5-1e-12)/5
    x=99;w=44;bottom=609;span=338
    for t in np.linspace(0,high,5):
        y=p.y(bottom-t*span/high)
        p.t(x-10,y,f'{100*t:.0f}%',15,False,MUTED,'right')
        p.line(x,y,x+w*13,y,RULE,.7)
    for i,q in enumerate(probs):
        selected=i==perm['observed']
        c=DARKORANGE if selected else GREEN
        cx=x+w*(i+.5)
        ht=span*q*p.k/high
        p.rect(cx-15,p.y(bottom)-ht,30,ht,c)
        p.b(cx,bottom+24,str(i),17,selected,c if selected else INK,'center')
        if q>.01:
            p.t(cx,p.y(bottom)-15,f'{q*100:.0f}%',14,True,c,'center')
        if selected:
            p.line(cx-11,p.y(bottom+43),cx+11,p.y(bottom+43),c,3)
    p.b(385,687,'Number of correct first choices',19,True,INK,'center')
    p.b(40,742,f"Observed count in orange. Exact upper-tail p = {perm['p']:.4g}.",21,True,DARKORANGE,width=640)
    p.b(40,795,'The test keeps the 8,192-token choices fixed and shuffles labels.\nTied or missing predictions cannot score under any permutation.',18,False,COPY,width=640)
    return p

def extension(r,e,d):
    p=Plate(5,'Did longer generation help?')
    p.b(40,166,f"{d['recovered']} extra prediction{'s' if d['recovered']!=1 else ''} passed quality checks",24,True,GREEN,width=640)
    p.b(40,207,'Each run continued until a natural stop or its token limit.',19,False,COPY,width=640)
    for x,lab in [(40,'Measure'),(508,'8,192 tokens'),(680,'12,000 tokens')]:
        p.b(x,265,lab,18,True,MUTED,'left' if x==40 else 'right')
    p.rule(289,INK,1)
    values=[
        ('Natural stops',lambda a:f"{a['qc']['completed']} / 72"),
        ('Passed quality checks',lambda a:f"{a['qc']['passed']} / 72"),
        ('Correct drug matches',lambda a:f"{a['correct']} / 12"),
        ('Correct class matches',lambda a:f"{a['correct_class']} / 12"),
        ('Generated tokens',lambda a:f"{a['qc']['tokens']:,}"),
        ('Generation time',lambda a:time_str(a['qc']['seconds']))]
    for i,(label,get) in enumerate(values):
        y=319+60*i
        p.b(40,y,label,21,False,COPY,width=310)
        for x,a in [(508,r),(680,e)]:p.b(x,y,get(a),21,True,GREEN if a is e else INK,'right',width=150)
        p.rule(y+30)
    p.b(40,698,f"Extra time  {time_str(d['additional_seconds'])}",24,True,INK)
    p.b(40,740,f"{d['continued']} runs continued beyond 8,192 tokens, adding {d['additional_tokens']:,} tokens.",19,False,COPY,width=640)
    cost=d['minutes_per_recovered']
    msg=(f"Each extra usable prediction cost {cost:.2f} minutes on average." if cost is not None
         else 'Time per additional usable prediction is undefined.')
    p.b(40,777,msg,19,False,COPY,width=640)
    p.b(40,813,'Times exclude the two pilot runs. Missing timings appear as n/a.',16,False,MUTED,width=640)
    return p
def performance(e):
    p=Plate(6,'CellGemma on the Mac Studio')
    jobs=[j for j in e['jobs'] if j['raw']]
    p.b(40,161,f"{len(jobs)} runs produced output, {e['qc']['completed']} stopped naturally",23,True,GREEN,width=640)
    p.b(40,201,'Each dot represents one run. The line marks the median.',18,False,MUTED)
    for i,(label,key,divisor,fmt) in enumerate([
            ('Tokens per second, including prompt time','tps',1,'.2f'),
            ('Generated tokens','tokens',1,',.0f'),
            ('Generation time in minutes','seconds',60,'.2f'),
            ('Peak sampled Metal driver memory in GiB','peak_driver',1024**3,'.2f')]):
        y=248+112*i
        arr=np.array([j[key]/divisor for j in jobs],float)
        p.b(40,y,label,19,True,INK,width=422)
        if not len(arr):
            p.b(680,y,'n/a',18,True,MUTED,'right')
            continue
        x0=40;w=640
        median=float(np.median(arr))
        p.b(680,y,f"Median  {median:{fmt}}",18,True,GREEN,'right',width=187)
        hi=extent(arr)
        # Reproducible, non-random vertical offset. Only x carries information.
        p.line(x0,p.y(y+63),x0+w,p.y(y+63),RULE,1)
        for k,q in enumerate(arr):
            p.a.add_patch(Circle((x0+w*q/hi,p.y(y+40+((k*7)%17-8)*1.8)),3.45,
                                 facecolor=GREEN,edgecolor='none',alpha=.5))
        medx=x0+w*median/hi
        p.line(medx,p.y(y+16),medx,p.y(y+63),ORANGE,2.1)
        for frac in [0,.5,1.]:
            p.b(40+w*frac,y+79,(f"{hi*frac:,.0f}" if key=="tokens" else f"{hi*frac:g}"),15,False,MUTED,'left' if not frac else 'right' if frac==1 else 'center')
    p.rule(680,INK,1)
    elapsed=None
    if jobs:
        elapsed=(max(datetime.datetime.fromisoformat(j['finished']) for j in jobs)
                 - min(datetime.datetime.fromisoformat(j['started']) for j in jobs)).total_seconds()
    p.b(40,711,'Main run elapsed time',20,True)
    p.b(680,711,time_str(elapsed),22,True,GREEN,'right')
    p.b(40,751,'Generation time per usable drug prediction',19,True,width=470)
    p.b(680,751,time_str(e['seconds_per_usable_drug']),21,True,GREEN,'right')
    p.b(40,802,'Elapsed time spans the first to last recorded output, including gaps.\nGeneration time excludes model loading and both pilot calls.',17,False,MUTED,width=640)
    return p

def example(r,e,genes,y):
    # This display rule never uses the magnitude of model performance to choose a drug.
    for stage,res in [('primary_8192',r),('extended_12000',e)]:
        for i,row in enumerate(res['rows']):
            if row['status']=='unscorable':continue
            with np.load(f'analysis/{stage}/aggregate.npz') as data:
                check(np.array_equal(genes,data['genes']),'Aggregate order')
                pred=data['predicted'][i]
            # Magnitude selects display genes only, after all-gene analysis.
            ix=np.lexsort((genes,-np.abs(y[i])))[:8]
            estimates=[]
            for j in res['jobs']:
                if j['eligible'] and j['drug']==row['drug']:
                    with np.load(j['npz']) as a:
                        lookup={sym:k for k,sym in enumerate(a['genes'])}
                        estimates.append(a['change'][[lookup[g] for g in genes[ix]]])
            return dict(name=row['drug'],cutoff=res['cutoff'],genes=genes[ix].tolist(),measured=y[i,ix].tolist(),
                        predicted=pred[ix].tolist(),raw=np.array(estimates).tolist(),rho=row['similarity'])
    return None

def signature(ex):
    p=Plate(7,'One drug across two expression scales')
    if not ex:
        p.b(40,400,'No drug had a scorable prediction at either cutoff.',22,True,GREEN,width=640)
        p.b(40,465,'A comparison requires a valid result for each starting profile.',19,False,COPY,width=640)
        return p
    p.b(40,165,f"{ex['name']} at {ex['cutoff']:,} tokens",23,True,GREEN)
    p.b(680,165,f"All genes   ρ = {ex['rho']:.3f}",19,True,INK,'right')
    p.b(40,207,'First scorable drug in panel order. The eight genes shown had the\nlargest measured changes by magnitude for this drug.',17.5,False,MUTED,width=640)
    raw=np.array(ex['raw'])
    p.b(40,287,'Gene',18,True)
    for i,g in enumerate(ex['genes']):p.b(40,333+43*i,g,17.5,True,COPY,width=104)
    for cx,values,title,unit,lim,c in [
            (271,ex['predicted'],'CellGemma','Change in log1p expression',extent(raw),GREEN),
            (552,ex['measured'],'PIE measurement','Log2 fold change',extent(ex['measured']),DARKORANGE)]:
        span=115
        p.b(cx,269,title,19,True,c,'center')
        p.b(cx,294,unit,16,False,MUTED,'center',width=245)
        p.line(cx,p.y(311),cx,p.y(656),MUTED,1)
        for k,v in enumerate(values):
            y=p.y(333+43*k)
            p.line(cx-span,y,cx+span,y,RULE,.7)
            if c==GREEN:
                p.line(cx+span*raw[:,k].min()/lim,y,cx+span*raw[:,k].max()/lim,y,c,2.4)
            p.a.add_patch(Circle((cx+span*v/lim,y),5.6,color=c))
        for x,lab in [(cx-span,signed(-lim)),(cx,'0'),(cx+span,signed(lim))]:
            p.b(x,679,lab,15,False,MUTED,'center')
    p.rule(708)
    p.b(40,751,f"Green dots show averages with equal weight per starting profile.\nGreen lines span {len(raw)} usable runs and show technical variability.",18,False,COPY,width=640)
    p.b(40,808,'The two axes use different units. No biological interval is shown.',17,False,MUTED,width=640)
    return p

def proof():
    """Verify all image/PDF dimensions, presence of extractable text and rasterized content."""
    for folder,sizes in [(FIG,(3200,3266))]:
        images=[]
        for i,name in enumerate(NAMES,1):
            base=folder/f'{i:02d}-{name}'
            svg=base.with_suffix('.svg').read_text()
            check('<svg' in svg and 'MOSAIC' in svg,'SVG export')
            png=base.with_suffix('.png')
            with Image.open(png) as img:
                check(img.width==sizes[0] and abs(img.height-sizes[1])<=1,'PNG dimensions')
                img.verify()
            with pdf.open(base.with_suffix('.pdf')) as doc:
                check(len(doc)==1 and 'MOSAIC' in doc[0].get_text(),'PDF export')
                pix=doc[0].get_pixmap()
                images.append(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
        sheet(images,folder.name+'-pdf',410)
        sheet(sorted(folder.glob('[0-9][0-9]-*.png')),folder.name+'-png',410)
def all_outputs():
    panel=load_design()
    p,e,d,genes,y=load_results(panel)
    ex=example(p,e,genes,y)
    publish(QA/'signature-values.json',(json.dumps(ex,indent=2,allow_nan=False)+'\n').encode())
    for i,plate in enumerate([design(panel),matching(p),pairs(panel,p),
                              chance(p),extension(p,e,d),performance(e),
                              signature(ex)],1):
        plate.save(i);plate.close()
    proof()
    report=dict(files={str(path):digest(path) for path in OUTPUTS},
                source_sha256={f:digest(f) for f in ['manifests/statistics.json','manifests/experiment.json',
                       'metadata/panel.json','src/visuals.py']},
                warnings=WARNINGS,visual_inspection='Contact sheets require human inspection before release.')
    publish('manifests/visuals.json',(json.dumps(report,indent=2,sort_keys=True)+'\n').encode())
    print('Saved',len(OUTPUTS),'files. Review',QA,'and',len(WARNINGS),'layout warnings.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['design','all','verify'])
    stage=parser.parse_args().stage
    if stage=='design':
        first()
        check(not WARNINGS,str(WARNINGS))
    elif stage=='verify':
        report=read('manifests/visuals.json')
        for path,sha in {**report['files'],**report['source_sha256']}.items():
            check(digest(path)==sha,path)
        proof()
        print('Verified artifact hashes and figure dimensions.',report['warnings'])
    else:all_outputs()

if __name__=='__main__':main()
