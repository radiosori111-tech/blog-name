import json,numpy as np,soundfile as sf,sys
tl=json.load(open('timeline.json')); SR=48000
tot=sum(d for _,d in tl['timeline'])
out=np.zeros(int(tot*SR)+SR)
for i,(t0,d) in enumerate(tl['timeline']):
    w,sr=sf.read(f's{i+1}.wav')
    if w.ndim>1: w=w.mean(1)
    w=np.interp(np.arange(int(len(w)*SR/sr))*sr/SR,np.arange(len(w)),w)
    s=int((t0+0.08)*SR); out[s:s+len(w)]+=w*0.95
    # soft whoosh at each cut
    n=int(0.35*SR); nz=np.random.default_rng(i).normal(0,1,n); 
    k=np.exp(-np.linspace(0,1,n)*6)*np.sin(np.linspace(0,np.pi,n)); 
    from numpy.fft import rfft,irfft
    nz=irfft(rfft(nz)*np.exp(-np.linspace(0,8,n//2+1)),n)
    s2=max(0,int(t0*SR)-n//3); out[s2:s2+n]+=nz/np.abs(nz).max()*k*0.10
# warm pad BGM: Cmaj7-Am7-Fmaj7-G6, 4s each, lowpassed
t=np.arange(len(out))/SR; bgm=np.zeros_like(out)
ch=[[261.6,329.6,392,493.9],[220,261.6,329.6,392],[174.6,220,261.6,329.6],[196,246.9,293.7,329.6]]
for j in range(int(tot/4)+2):
    s=int(j*4*SR); e=min(len(out),s+int(4.4*SR))
    if s>=len(out): break
    tt=t[s:e]-t[s]; env=np.minimum(1,tt/0.6)*np.minimum(1,(4.4-tt)/0.8)
    for f in ch[j%4]:
        bgm[s:e]+=env*(np.sin(2*np.pi*f/2*tt)*0.5+np.sin(2*np.pi*f*tt+0.3*np.sin(2*np.pi*0.5*tt))*0.25)
    # light pluck on beat
    for b in range(8):
        ps=s+int(b*0.5*SR)
        if ps>=e: break
        pe=min(e,ps+int(0.4*SR)); pt=t[ps:pe]-t[ps]
        bgm[ps:pe]+=np.sin(2*np.pi*ch[j%4][b%4]*2*pt)*np.exp(-pt*9)*0.35
bgm/=np.abs(bgm).max(); out+=bgm*0.07
out=out[:int(tot*SR)]; out/=max(1,np.abs(out).max()/0.95)
sf.write('mix.wav',np.stack([out,out],1),SR)
