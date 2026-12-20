import cv2, numpy as np, json, subprocess, sys, os, re, soundfile as sf
from PIL import Image, ImageDraw, ImageFont, ImageFilter
W,H,FPS=720,1280,30
A='a/'; FB=A+'Pretendard-'
def font(w,s): return ImageFont.truetype(FB+w+'.otf',s)
L=json.load(open('tts.json'))
# display subtitles (match narration; numbers as digits)
SUB=[
"로또를 왜 돈 주고 사요?|토스 켰더니,|공짜로 5장 받았어요.",
"진짜 로또는 아니에요.|토스 이벤트인데,|실제 로또 [당첨번호]로 추첨해요.",
"들어가는 길이 숨어 있어요.|맨 아래 [혜택] 탭,|[함께 토스 켜기]를 누르세요.",
"[1,000만원 로또 받기]가 뜨면,|광고 보고 한 장.|하루 최대 [3장]이에요.",
"근데 켤 때마다 뜨진 않아요.|안 뜨면 시간을 두고|다시 켜 보세요.",
"번호는 [직접] 골라도 되고,|[자동]으로 받아도 돼요.",
"응모는 일요일 0시부터|토요일 [밤 8시]까지.|매일 받으면 한 회차에 [21장]이에요.",
"1등 [1,000만 원],|2등 [500만 원],|3등 [300만 원].",
"단, 당첨자끼리 [나눠서] 받고,|다음 회차로 쌓이지 않아요.",
"4등은 [1,000원],|5등은 다음 회차 [로또 3장]이에요.",
"제 결과요?|지난주엔 하나도 안 맞아서,|[꽝]이었어요.",
"그래도 다음 회차용으로,|벌써 [5장] 받아 뒀죠.",
"만 19세 이상이면 누구나.|이번 주 [토요일 밤 8시] 전에|들어가 보세요.",
]
KEY=[None,"토스 무료 로또","혜택 → 함께 토스 켜기","하루 최대 3장","켤 때마다 뜨진 않아요","번호는 직접·자동",
"일요일 0시 ~ 토요일 밤 8시","토스 로또 당첨금","1~3등은 나눠 받기","4등 · 5등","직접 응모해 봤더니","다음 회차 응모 완료","만 19세 이상"]
# scene: (src, start, crop_cx, keyshot, keyfit)
SC=[("cover",0,0.5,None,None),
("v/42630.mp4",0.3,None,A+'490_09_next5.jpg','top'),
("v/42621.mp4",0.2,None,A+'490_03_benefit_tab.jpg','crop'),
("v/42630.mp4",5.0,None,A+'490_04_together.jpg','crop'),
("v/10455.mp4",1.0,0.5,None,None),
("v/39798.mp4",1.0,0.62,None,None),
("v/28886.mp4",1.0,0.55,None,None),
("gfx",0,0,None,None),
("gfx",6,0,None,None),
("gfx",12,0,None,None),
("v/42750.mp4",0.5,None,A+'490_08_round81.jpg','fit'),
("v/42621.mp4",4.0,None,A+'490_09_next5.jpg','top'),
("v/4808.mp4",3.0,0.5,None,None)]
CARDS={7:[("1등","1,000만 원"),("2등","500만 원"),("3등","300만 원")],
8:[("1~3등","당첨자끼리 나눔"),("남으면","이월 없음")],
9:[("4등","1,000원"),("5등","로또 3장")]}
N=int(sys.argv[1]) if len(sys.argv)>1 else len(SC)
GAP=0.28
durs=[sf.info(f's{i+1}.wav').duration for i in range(N)]
# vignette
yy,xx=np.mgrid[0:H,0:W]; vg=np.sqrt(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)
VIG=np.clip(1-(vg-0.55)*0.55,0.55,1)[...,None].astype(np.float32)
def grade(f):
    f=f.astype(np.float32)/255
    f=np.clip((f-0.5)*1.08+0.47,0,1)          # contrast, slightly darker
    f[...,0]*=1.04; f[...,2]*=0.97            # teal shadows (BGR: B up), warm highlights
    f=f*VIG
    return np.clip(f*255,0,255).astype(np.uint8)
def order(pts):
    c=pts.mean(0); a=np.arctan2(pts[:,1]-c[1],pts[:,0]-c[0]); p=pts[np.argsort(a)]
    i=np.argmin(p.sum(1)); return np.roll(p,-i,0)  # tl,tr,br,bl (clockwise in image coords)
def find_quad(fr):
    hsv=cv2.cvtColor(fr,cv2.COLOR_BGR2HSV)
    m=cv2.inRange(hsv,(40,120,100),(85,255,255))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None,m
    c=max(cs,key=cv2.contourArea)
    if cv2.contourArea(c)<2000: return None,m
    h=cv2.convexHull(c); per=cv2.arcLength(h,True)
    for e in np.linspace(0.01,0.08,15):
        ap=cv2.approxPolyDP(h,e*per,True)
        if len(ap)==4: return order(ap.reshape(4,2).astype(np.float32)),m
    return order(cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)),m
def prep_shot(path,aspect,mode):
    im=cv2.imread(path); h,w=im.shape[:2]
    if mode=='crop':
        tw=int(h*aspect)
        if tw<=w: x0=(w-tw)//2; return im[:,x0:x0+tw]
        th=int(w/aspect); return im[:th]
    if mode=='top':
        th=int(w/aspect)
        if th>=h: pad=np.full((th,w,3),(246,244,242),np.uint8); pad[:h]=im; return pad
        return im[:th]
    # fit with padding
    if w/h>aspect: th=int(w/aspect); pad=np.full((th,w,3),(246,244,242),np.uint8); y0=(th-h)//2; pad[y0:y0+h]=im; return pad
    tw=int(h*aspect); pad=np.full((h,tw,3),(246,244,242),np.uint8); x0=(tw-w)//2; pad[:,x0:x0+w]=im; return pad
def comp_screen(fr,shot_path,mode,state):
    q,m=find_quad(fr)
    if q is None: q=state.get('q')
    if q is None: return fr,None
    if 'q' in state: q=0.6*state['q']+0.4*q  # smooth
    state['q']=q
    q=q.mean(0)+(q-q.mean(0))*1.05
    w=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2; h=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    key=(shot_path,mode,round(w/h,2))
    if state.get('k')!=key: state['k']=key; state['s']=prep_shot(shot_path,w/h,mode)
    s=state['s']; sh,sw=s.shape[:2]
    M=cv2.getPerspectiveTransform(np.float32([[0,0],[sw,0],[sw,sh],[0,sh]]),q)
    warp=cv2.warpPerspective(s,M,(fr.shape[1],fr.shape[0]),flags=cv2.INTER_AREA)
    poly=np.zeros(fr.shape[:2],np.uint8); cv2.fillConvexPoly(poly,q.astype(np.int32),255)
    
    al=cv2.GaussianBlur(cv2.bitwise_and(poly,m),(5,5),0).astype(np.float32)[...,None]/255
    # brighten screen a bit like a lit display, slight glare
    out=(fr*(1-al)+warp*al).astype(np.uint8)
    band=(cv2.dilate(poly,np.ones((15,15),np.uint8))>0)&(al[...,0]<0.5)
    b,g,r=out[...,0].astype(np.int16),out[...,1].astype(np.int16),out[...,2].astype(np.int16)
    g2=np.minimum(g,(np.maximum(r,b)*1.05).astype(np.int16)); out[...,1]=np.where(band,g2,g).astype(np.uint8)
    return out,q.mean(0)
class Src:
    def __init__(s,p,start):
        s.cap=cv2.VideoCapture(p); s.fps=s.cap.get(cv2.CAP_PROP_FPS); s.n=s.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        s.cap.set(cv2.CAP_PROP_POS_FRAMES,int(start*s.fps)); s.idx=int(start*s.fps); s.last=None; s.t0=start
    def at(s,t):
        want=int((s.t0+t)*s.fps)
        while s.idx<=want or s.last is None:
            ok,f=s.cap.read()
            if not ok: break
            s.last=f; s.idx+=1
        return s.last
def crop916(fr,cx,zoom):
    h,w=fr.shape[:2]; ch=h/zoom; cw=ch*9/16
    if cw>w: cw=w; ch=cw*16/9
    x=np.clip(cx*w-cw/2,0,w-cw); y=(h-ch)/2
    M=np.float32([[W/cw,0,-x*W/cw],[0,H/ch,-y*H/ch]])
    return cv2.warpAffine(fr,M,(W,H),flags=cv2.INTER_LINEAR)
# ---- text overlay helpers (PIL RGBA -> cached)
def parse(t):
    parts=re.split(r'(\[[^\]]*\])',t); out=[]
    for p in parts:
        if not p: continue
        out.append((p[1:-1],True) if p.startswith('[') else (p,False))
    return out
FS=font('Bold',50)
def cap_img(chunk):
    segs=parse(chunk); d=ImageDraw.Draw(Image.new('RGBA',(1,1)))
    tw=sum(d.textlength(t,font=FS) for t,_ in segs)
    lines=[segs]
    if tw>W-120:  # split into two lines at nearest space to middle
        plain=''.join(t for t,_ in segs); mid=len(plain)//2
        sp=[i for i,c in enumerate(plain) if c==' ']; k=min(sp,key=lambda i:abs(i-mid)) if sp else mid
        a,b=[],[]; pos=0
        for t,h in segs:
            for c in t:
                (a if pos<k else b).append((c,h)); pos+=1
        def merge(cs):
            r=[]
            for c,h in cs:
                if r and r[-1][1]==h: r[-1]=(r[-1][0]+c,h)
                else: r.append((c,h))
            return r
        lines=[merge(a),merge(b)]
        lines[1]=[(lines[1][0][0].lstrip(),lines[1][0][1])]+lines[1][1:]
    lw=[sum(d.textlength(t,font=FS) for t,_ in ln) for ln in lines]
    bw=int(max(lw))+64; lh=66; bh=lh*len(lines)+36
    im=Image.new('RGBA',(W,H),(0,0,0,0)); dd=ImageDraw.Draw(im)
    bx=(W-bw)//2; by=820
    dd.rounded_rectangle([bx,by,bx+bw,by+bh],18,fill=(0,0,0,165))
    for j,ln in enumerate(lines):
        x=(W-lw[j])/2; y=by+18+j*lh
        for t,h in ln:
            dd.text((x,y),t,font=FS,fill=(255,214,0) if h else (255,255,255)); x+=dd.textlength(t,font=FS)
    return np.array(im)
FK=font('SemiBold',34)
def key_img(t):
    im=Image.new('RGBA',(W,H),(0,0,0,0)); sh=Image.new('RGBA',(W,H),(0,0,0,0))
    ImageDraw.Draw(sh).text((W/2,170),t,font=FK,fill=(0,0,0,200),anchor='mm')
    sh=sh.filter(ImageFilter.GaussianBlur(4)); im.alpha_composite(sh)
    ImageDraw.Draw(im).text((W/2,170),t,font=FK,fill=(255,255,255,255),anchor='mm')
    return np.array(im)
FP=font('ExtraBold',64)
def prize_img(rows,k):
    im=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(im)
    for i,(a,b) in enumerate(rows[:k]):
        y=330+i*120
        d.rounded_rectangle([90,y,W-90,y+100],24,fill=(255,255,255,235))
        d.text((130,y+50),a,font=FP,fill=(49,130,246),anchor='lm')
        d.text((W-130,y+50),b,font=FP,fill=(20,20,20),anchor='rm')
    return np.array(im)
def make_bokeh():
    import random; random.seed(11)
    BW,BH=int(W*1.5),int(H*1.3)
    yv=np.linspace(0,1,BH)[:,None,None]; bg=(np.array([10,14,30])*(1-yv)+np.array([28,12,40])*yv)*np.ones((1,BW,1))
    img=Image.fromarray(bg.astype('uint8')); bk=Image.new('RGB',(BW,BH),0); d=ImageDraw.Draw(bk)
    for i in range(60):
        r=random.randint(20,100); cx=random.randint(0,BW); cy=random.randint(0,BH)
        c=random.choice([(255,190,70),(255,150,60),(80,140,255),(255,90,120),(255,220,140)]); a=random.uniform(.2,.6)
        d.ellipse([cx-r,cy-r,cx+r,cy+r],fill=tuple(int(v*a) for v in c))
    from PIL import ImageChops
    img=ImageChops.add(img,bk.filter(ImageFilter.GaussianBlur(16)))
    return cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
BOK=make_bokeh()
def gfx_frame(t0,t):
    x=int((t0+t)*14)%(BOK.shape[1]-W); y=int((BOK.shape[0]-H)/2+np.sin((t0+t)/3)*40)
    return BOK[y:y+H,x:x+W].copy()
def over(fr,rgba,alpha=1.0):
    a=rgba[...,3:4].astype(np.float32)/255*alpha
    bgr=rgba[...,[2,1,0]].astype(np.float32)
    return (fr*(1-a)+bgr*a).astype(np.uint8)
cover=cv2.imread('cover.png')
proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
 '-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','vid.mp4'],stdin=subprocess.PIPE)
rng=np.random.default_rng(1)
timeline=[]; T=0
for i in range(N):
    D=durs[i]+GAP; timeline.append((T,D)); src,st,cx,shot,mode=SC[i]
    S=None if src in ('cover','gfx') else Src(src,st)
    chunks=SUB[i].split('|'); w=np.array([len(re.sub(r'[\[\] ,.?]','',c))+2 for c in chunks],float); bnd=np.cumsum(w)/w.sum()*durs[i]
    caps=[cap_img(c) for c in chunks]; kimg=key_img(KEY[i]) if KEY[i] else None
    state={}; nf=int(round(D*FPS)); ccx=cx
    for f in range(nf):
        t=f/FPS; p=t/D
        if src=='gfx':
            fr=gfx_frame(st,t)
            if kimg is not None: fr=over(fr,kimg,min(1,t/0.3))
            rows=CARDS[i]; k=min(len(rows),1+int(t/max(0.4,durs[i]/len(rows))))
            fr=over(fr,prize_img(rows,k))
            ci=min(int(np.searchsorted(bnd,t)),len(caps)-1); fr=over(fr,caps[ci])
        elif S is None:
            z=1.0+0.07*p; fr=cv2.resize(cover,None,fx=z*W/1080,fy=z*W/1080,interpolation=cv2.INTER_AREA)
            y0=(fr.shape[0]-H)//2; x0=(fr.shape[1]-W)//2; fr=fr[y0:y0+H,x0:x0+W].copy()
        else:
            raw=S.at(t*0.9)
            if shot:
                raw,qc=comp_screen(raw,shot,mode,state)
                if qc is not None and cx is None:
                    tgt=qc[0]/raw.shape[1]; ccx=tgt if ccx is None else 0.9*ccx+0.1*tgt
            z=1.0+0.06*p+(0.04*max(0,1-t/0.25))  # slow push + tiny punch-in at cut
            fr=grade(crop916(raw,ccx if ccx is not None else 0.5,z))
            if kimg is not None: fr=over(fr,kimg,min(1,t/0.3))
            ci=int(np.searchsorted(bnd,t)); ci=min(ci,len(caps)-1)
            fr=over(fr,caps[ci])
        n=rng.normal(0,4,(H//2,W//2,1)).astype(np.float32); n=cv2.resize(n,(W,H))[...,None]
        fr=np.clip(fr.astype(np.float32)+n,0,255).astype(np.uint8)
        proc.stdin.write(fr.tobytes())
    T+=D; print('scene',i+1,flush=True)
proc.stdin.close(); proc.wait()
json.dump({'timeline':timeline,'durs':durs,'gap':GAP},open('timeline.json','w'))
