import random, math
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops
import numpy as np
W,H=1080,1920
F='a/Pretendard-'
def font(w,s): return ImageFont.truetype(F+w+'.otf',s)
random.seed(7)
# background gradient
y=np.linspace(0,1,H)[:,None]; x=np.linspace(0,1,W)[None,:]
top=np.array([10,14,30]); bot=np.array([28,12,40])
bg=(top*(1-y[...,None])+bot*y[...,None])*np.ones((1,W,1))
img=Image.fromarray(bg.astype('uint8'))
# bokeh
bk=Image.new('RGB',(W,H),0); d=ImageDraw.Draw(bk)
for i in range(38):
    r=random.randint(25,110); cx=random.randint(-50,W+50); cy=random.randint(0,H)
    c=random.choice([(255,190,70),(255,150,60),(80,140,255),(255,90,120),(255,220,140)])
    a=random.uniform(.25,.7); d.ellipse([cx-r,cy-r,cx+r,cy+r],fill=tuple(int(v*a) for v in c))
bk=bk.filter(ImageFilter.GaussianBlur(14))
img=ImageChops.add(img,bk)
# lotto balls (blurred depth)
def ball(r,c):
    s=r*2; b=np.zeros((s,s,4))
    yy,xx=np.mgrid[0:s,0:s]; dx=(xx-r)/r; dy=(yy-r)/r; dd=np.sqrt(dx**2+dy**2)
    m=dd<=1
    light=np.clip(1-np.sqrt((dx+.35)**2+(dy+.4)**2)*0.75,0,1)
    col=np.array(c)[None,None,:]*(0.45+0.75*light[...,None])
    spec=np.clip(1-np.sqrt((dx+.4)**2+(dy+.45)**2)/0.28,0,1)**2*255
    col=np.clip(col+spec[...,None],0,255)
    b[...,:3]=col; b[...,3]=m*255
    return Image.fromarray(b.astype('uint8'),'RGBA')
for (cx,cy,r,c,bl) in [(140,330,95,(250,170,40),6),(950,520,120,(60,120,240),10),(120,1640,130,(235,70,80),12),(960,1520,85,(40,170,140),4),(860,250,55,(120,120,130),3),(300,1180,48,(250,170,40),8)]:
    bb=ball(r,c).filter(ImageFilter.GaussianBlur(bl)); img.paste(bb,(cx-r,cy-r),bb)
# phone mockup
scr=Image.open('a/490_09_next5.jpg').convert('RGB')
pw,ph=600,820
s2=scr.resize((pw-40, int(scr.height*(pw-40)/scr.width)))
shot=Image.new('RGB',(pw-40,ph-60),(242,244,246)); shot.paste(s2,(0,30))
phone=Image.new('RGBA',(pw,ph),(0,0,0,0)); pd=ImageDraw.Draw(phone)
pd.rounded_rectangle([0,0,pw-1,ph-1],70,fill=(20,20,24,255),outline=(90,90,100,255),width=4)
mask=Image.new('L',shot.size,0); ImageDraw.Draw(mask).rounded_rectangle([0,0,shot.width-1,shot.height-1],50,fill=255)
phone.paste(shot,(20,30),mask)
pd.rounded_rectangle([pw//2-70,44,pw//2+70,72],14,fill=(20,20,24,255))
rot=phone.rotate(-7,expand=True,resample=Image.BICUBIC)
P=150
glow=Image.new('RGBA',(rot.width+2*P,rot.height+2*P),(0,0,0,0)); glow.paste((255,200,80,150),(P,P),rot.split()[3])
glow=glow.filter(ImageFilter.GaussianBlur(45))
ox,oy=(W-rot.width)//2+15,290
img=img.convert('RGBA'); img.alpha_composite(glow,(ox-P,oy-P)); img.alpha_composite(rot,(ox,oy))
# darken lower for text
grad=np.zeros((H,W,4),dtype='uint8'); a=np.clip((np.linspace(0,1,H)-0.5)/0.3,0,1)*200
grad[...,3]=a[:,None].astype('uint8'); img.alpha_composite(Image.fromarray(grad,'RGBA'))
# vignette
v=np.sqrt(((np.mgrid[0:H,0:W][1]-W/2)/(W/2))**2+((np.mgrid[0:H,0:W][0]-H/2)/(H/2))**2)
vig=np.zeros((H,W,4),dtype='uint8'); vig[...,3]=np.clip((v-0.7)*260,0,170).astype('uint8')
img.alpha_composite(Image.fromarray(vig,'RGBA'))
d=ImageDraw.Draw(img)
# top pill
f=font('Bold',50); t='토스 무료 로또'; tw=d.textlength(t,font=f)
d.rounded_rectangle([(W-tw)/2-34,120,(W+tw)/2+34,200],40,fill=(49,130,246,255))
d.text((W/2,160),t,font=f,fill='white',anchor='mm')
# caption box (Mirr style)
box=Image.new('RGBA',(W,H),(0,0,0,0)); bd=ImageDraw.Draw(box)
bd.rounded_rectangle([70,1220,W-70,1560],34,fill=(0,0,0,175))
img.alpha_composite(box)
d=ImageDraw.Draw(img)
f1=font('ExtraBold',118)
def stroke_text(xy,t,f,fill):
    d.text(xy,t,font=f,fill=fill,anchor='mm',stroke_width=3,stroke_fill=(0,0,0))
stroke_text((W/2,1315),'"로또를 왜',f1,'white')
stroke_text((W/2,1460),'돈 주고 사?"',f1,(255,214,0))
f2=font('Bold',64)
t1='토스 켰더니 '; t2='공짜로 5장'
w1=d.textlength(t1,font=f2); w2=d.textlength(t2,font=f2); x0=(W-w1-w2)/2
d.text((x0,1640),t1,font=f2,fill='white',anchor='lm',stroke_width=3,stroke_fill='black')
d.text((x0+w1,1640),t2,font=f2,fill=(255,214,0),anchor='lm',stroke_width=3,stroke_fill='black')
# grain
n=np.random.normal(0,7,(H,W,1)); arr=np.clip(np.array(img.convert('RGB')).astype(float)+n,0,255).astype('uint8')
out=Image.fromarray(arr)
import sys
out.save(sys.argv[1]); out.resize((720,1280),Image.LANCZOS).save(sys.argv[1].replace('.png','_720.png'))
