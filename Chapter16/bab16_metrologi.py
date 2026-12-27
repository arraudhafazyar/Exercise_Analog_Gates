"""SYS-ANALOG-01: model metrologi 2 kanal (V, I) memakai angka Bab 10-13. python3 bab16_metrologi.py
Rantai: sensor -> RC input -> AFE x50 -> mux -> SAR 10 bit 400 kS/s (V,I bergantian) -> P = mean(v*i)
KNOWN  : gain 50, FS 0-20 mV, noise 75 uVrms, LSB 1.172 mV, skew mux 2.5 us, comparator offset sigma 13 mV
ASSUMED: sigma Cu CDAC 0.5%, mains 50 Hz, resistor AFE ideal"""
import numpy as np
F=50.;FS=400e3;TS=1/FS;N=10;VR=1.2;A=8e-3
def weights(r,su=.005):
    w=2.**np.arange(N);w=w+su*np.sqrt(w)*r.standard_normal(N);return w/(w.sum()+1)
def sar(v,w,vref=VR,off=0.,n=0.,r=None):
    x=(v+off+(n*r.standard_normal(v.shape) if n else 0))/vref;a=np.zeros_like(x);d=np.zeros(x.shape,int)
    for b in range(N-1,-1,-1):
        k=x>=a+w[b];a+=k*w[b];d+=k.astype(int)<<b
    return d
IDEAL=2.**np.arange(N)/2**N
def lp(tau,h):  # RC orde 1
    H=1/(1+2j*np.pi*F*h*tau);return abs(H),np.angle(H)
def meter(pf=.5,ki=1.,kv=1.,tauV=100e-6,tauI=80e-6,skew=TS,dtcal=0.,T=1.,vref=VR,w=IDEAL,off=0.,noise=0.,r=None,harm=(),ideal=False,aff=(1.,0.)):
    """return P terukur / P benar, dalam satuan A^2/2. harm=[(orde,amp_v,amp_i,fasa_i)]"""
    global F
    n=np.arange(int(T*FS/2));tv=n*2*TS;ti=tv+skew;w0=2*np.pi*F;ph=np.arccos(pf)
    comp=[(1,kv,ki,-ph)]+[(h,a,b,q) for h,a,b,q in harm]
    v=np.zeros(len(n));i=np.zeros(len(n));Pt=0
    for h,a,b,q in comp:
        mv,pv=lp(tauV,h);mi,pi=lp(tauI,h);v+=a*mv*np.sin(h*w0*tv+pv);i+=b*mi*np.sin(h*w0*ti+q+pi);Pt+=a*b*np.cos(q)
    if not ideal:
        q=lambda x:(((sar(.2+50*(A*x+10e-3),w,vref,off,noise,r)+.5)/1024*1.2-.2)/50-10e-3)/A
        v,i=q(v),q(i);v=v*aff[0]+aff[1];i=i*aff[0]+aff[1];v=v-v.mean();i=i-i.mean()
    if dtcal:  # geser kanal I mundur dtcal detik (interpolasi linear = delay pecahan)
        i=np.interp(tv-dtcal,tv,i)
    m=int(round(FS/2/F));L=int(round((len(v)-2*m)/(FS/2/F)));e=m+int(round(L*FS/2/F))   # buang 1 siklus tepi, sisa siklus bulat
    return 2*np.mean(v[m:e]*i[m:e])/Pt
def err(**k): return 100*(meter(**k)-1)
if __name__=='__main__':
    print('== lab skew buku (PF .5, 20 us)');ph=np.pi/3;x=2*np.pi*50*20e-6;print(' eksak %.4f%%, linear %.4f%%'%(100*(np.cos(ph+x)/.5-1),-100*np.tan(ph)*x))
    z=dict(tauV=0,tauI=0,skew=0,ideal=True)
    print('== (a) fasa RC 100/80us vs f');
    for f in(45,50,55,150,250,550): print('  %d Hz: %.4f deg'%(f,np.degrees(np.arctan(2*np.pi*f*80e-6)-np.arctan(2*np.pi*f*100e-6))))
    print('== (b) error vs PF: skew mux saja 2.5us | RC 100/80 saja | keduanya')
    for pf in(1,.8,.5,.25,.1): print('  PF %.2f  %+.4f  %+.4f  %+.4f %%'%(pf,err(pf=pf,**z|dict(skew=TS)),err(pf=pf,**z|dict(tauV=100e-6,tauI=80e-6)),err(pf=pf,**z|dict(tauV=100e-6,tauI=80e-6,skew=TS))))
    g=err(pf=1,**z|dict(tauV=100e-6,tauI=80e-6));print('  (gain RC 50 Hz saja %.4f%%)'%g)
    print('== (c) toleransi RC kanal I, tauV=tauI nominal 100us, PF .5')
    for d in(-.1,-.05,-.01,.01,.05,.1): print('  %+.0f%%: %+.4f%%'%(d*100,err(pf=.5,**z|dict(tauV=100e-6,tauI=100e-6*(1+d)))))
    print('== (d) kalibrasi fasa di 50 Hz, PF .5: sebelum, tepat, meleset 1 us')
    # dt efektif: I lebih awal 20 us (RC), tapi sampel I 2.5us telat
    B=dict(tauV=100e-6,tauI=80e-6,skew=TS,ideal=True)
    ds=np.arange(0,40e-6,.5e-6);es=[meter(pf=.5,dtcal=d,**B)/meter(pf=1,dtcal=d,**B)-1 for d in ds];d0=float(np.interp(0,-np.array(es),ds)) if es[0]>0 else float(np.interp(0,es,ds));print('  dtcal terbaik %.2f us'%(d0*1e6))
    gc=1/meter(pf=1,dtcal=d0,**B)
    for d in(0,d0,d0+1e-6):
        print('  dt %.2f us:'%(d*1e6),' '.join('PF%.2f %+.4f%%'%(pf,100*(gc*meter(pf=pf,dtcal=d,**B)-1)) for pf in(1,.5,.25)))
    print('== non-sinus: 3rd 5%/40%, 5th 3%/25%, setelah kalibrasi 50 Hz')
    H=[(3,.05,.4,-1.),(5,.03,.25,.7)];print('  sebelum %+.4f%%  sesudah %+.4f%%'%(100*(meter(pf=.5,harm=H,**B)-1),100*(gc*meter(pf=.5,harm=H,dtcal=d0,**B)-1)))
    print('  rumus VI cos phi memakai Vrms*Irms total akan memberi: %+.2f%%'%(100*((np.sqrt(1+.05**2+.03**2)*np.sqrt(1+.4**2+.25**2)*.5)/(.5+.05*.4*np.cos(1)+.03*.25*np.cos(.7))-1)))
    print('  sudut 5 Hz geser (45/55 Hz) sesudah kalibrasi:',end='')
    for f in(45,55): F=f;print(' %d Hz %+.4f%%'%(f,100*(gc*meter(pf=.5,dtcal=d0,**B)-1)),end='')
    F=50.;print()
    print('== ADC nyata: MC 60 chip (CDAC .5%, offset 13 mV, noise 3.75 mV di ADC), kalibrasi gain di PF1 arus penuh')
    Q=dict(tauV=100e-6,tauI=80e-6,skew=TS,dtcal=d0,noise=75e-6*50,T=.4)
    R={k:[] for k in('PF.5 100%','PF.5 10%','PF.5 1%','PF1 1%','PF.5 balik')}
    for s in range(60):
        r=np.random.default_rng(100+s);w=weights(r);o=float(np.clip(13e-3*r.standard_normal(),-50e-3,50e-3));q=dict(Q,w=w,off=o,r=r);c=1/meter(pf=1,**q)
        for k,a in(('PF.5 100%',dict(pf=.5)),('PF.5 10%',dict(pf=.5,ki=.1)),('PF.5 1%',dict(pf=.5,ki=.01)),('PF1 1%',dict(pf=1,ki=.01)),('PF.5 balik',dict(pf=-.5))): R[k].append(100*(c*meter(**q|a)-1))
    for k,v in R.items(): print('  %-11s mean %+.4f sd %.4f max|e| %.4f %%'%(k,np.mean(v),np.std(v),np.max(np.abs(v))))
    print('== VREF turun 0.345%% (ff 85C): daya %+.3f%%'%(100*(meter(pf=1,vref=1.2*(1-.00345),**dict(Q,noise=0))/meter(pf=1,**dict(Q,noise=0))-1)))
    print('== kalibrasi buku: a=%.3f b=%.4f y3=%.3f residual %+.3f'%((.845-.215)/.6,.215-1.05*.2,1.05*.5+.005,.538-.53))
    print('== jitter: SNR 32 ps @50 Hz %.0f dB, @1 kHz %.0f dB'%(-20*np.log10(2*np.pi*50*32e-12),-20*np.log10(2*np.pi*1e3*32e-12)))
    print('== F16-3 clock: energi = P * N_sampel * Ts_nominal')
    for fr,l in((.5,'clock turun ke 5 MHz'),(1.2,'pindah ke RC +20%'),(1+50e-6,'kristal +50 ppm')): print('  %-22s energi %+.3f%%'%(l,100*(fr-1)))
    tol=.10;win=.12;print('  monitor hitung vs RC osc +-10%% (ASSUMED), jendela +-12%%: error yang bisa lolos %+.1f%% .. %+.1f%%'%(100*((1-win)*(1-tol)-1),100*((1+win)*(1+tol)-1)))
