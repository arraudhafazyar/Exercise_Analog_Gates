"""Model SAR 10-bit: ideal -> nonideal. python3 model.py"""
import numpy as np
N=10;FS=1.2;LSB=FS/2**N;rng=np.random.default_rng(1)
def weights(sig_u=0,dmsb=0,rng=rng):
    w=2.**np.arange(N);w=w+sig_u*np.sqrt(w)*rng.standard_normal(N);w[-1]*=1+dmsb
    return w/(w.sum()+1)*FS
def sar(v,w=weights(),off=0,noise=0,gain=0,settle=0,vprev=0):
    v=np.asarray(v,float);v=v*(1+gain)+(vprev-v)*settle+off
    d=np.zeros(v.shape,int);acc=np.zeros(v.shape)
    for b in range(N-1,-1,-1):
        k=v+noise*rng.standard_normal(v.shape)>=acc+w[b];acc=acc+k*w[b];d=d+(k<<b)
    return d
def static(w):
    c=np.arange(2**N);lev=((c[:,None]>>np.arange(N))&1)@w;T=lev[1:]
    run=np.maximum.accumulate(T);T=run;l=(T[-1]-T[0])/(2**N-2);dnl=np.diff(T)/l-1;inl=(T-T[0])/l-np.arange(2**N-1);return dnl,inl
def enob(M=8192,cyc=1021,A=.59,**k):
    t=np.arange(M)/M;j=k.pop('jit',0);x=.6+A*np.sin(2*np.pi*cyc*t+j*rng.standard_normal(M))+k.pop('vn',0)*rng.standard_normal(M)
    X=abs(np.fft.rfft((sar(x,**k)-511.5)))**2;X[0]=0;s=X[cyc];return 10*np.log10(s/(X.sum()-s)),
E_=lambda s:(s-1.76)/6.02
if __name__=='__main__':
    print('LSB mV',LSB*1e3,'rms q uV',LSB/12**.5*1e6,'settle N+1 ln2',11*np.log(2))
    print('kT/C 5p uV',np.sqrt(1.38e-23*300/5e-12)*1e6)
    for lab,k in [('ideal',{}),('off 5m',dict(off=5e-3)),('noise 1.24m input',dict(vn=1.24e-3)),('noise 3.8m',dict(vn=3.8e-3)),('cmp noise .3m',dict(noise=.3e-3)),('MSB+1%',dict(w=weights(0,.01)))]:
        s=enob(**k)[0];print(lab,'SNDR %.2f dB ENOB %.2f'%(s,E_(s)))
    for lab,w in (('ideal',weights()),('msb+1%',weights(0,.01)),('msb-1%',weights(0,-.01))): 
        d,i=static(w);print(lab,'DNL %.2f..%.2f INL maks %.2f, missing %d'%(d.min(),d.max(),abs(i).max(),(d<-.99).sum()))
    for su in(.005,.01,.02,.03):
        r=np.random.default_rng(3);L=[static(weights(su,rng=r)) for _ in range(1000)];print('sigma Cu',su,'yield |DNL|<.5&|INL|<1: %.1f%%'%(100*np.mean([abs(a).max()<.5 and abs(b).max()<1 for a,b in L])),'95%% DNL %.2f'%np.percentile([abs(a).max() for a,b in L],95))
    # averaging: 24.7u in-band (0.1-1k), total 75u
    for M in(1,2,3,4,8,16): 
        q=LSB/12**.5/50*1e6;kt=np.sqrt(1.38e-23*300/5e-12)/50*1e6
        print('avg',M,'uVrms input %.1f'%np.sqrt(24.7**2+(75**2-24.7**2+q*q+kt*kt)/M))
    # RMS/P/E : beban sinus 1 kHz, Vd 10m +- 8m
    f=1e3;fs=100e3;n=np.arange(100000);t=n/fs;T=len(n)/fs
    vt=8e-3*np.sin(2*np.pi*f*t);it=.5*np.sin(2*np.pi*f*t-np.pi/3)
    aq=lambda s,g=0,o=0:((sar(.2+50*(s+10e-3),off=o,gain=g)+.5)*LSB-.2)/50-10e-3
    # kanal V: 8 mV mewakili 8 V (skala 1000); kanal I: 8 mV mewakili 0.5 A
    Vt=vt*1e3;It=it
    def rep(l,dt=0,o=0,g=0):
        v=aq(vt,g,o)*1e3;i=aq(8e-3*np.sin(2*np.pi*f*(t+dt)-np.pi/3),g,o)/8e-3*.5
        P=np.mean(v*i);print(l,'Vrms %.4f Irms %.4f P %.4f W E %.4f J err P %.3f%%'%(np.sqrt(np.mean(v*v)),np.sqrt(np.mean(i*i)),P,P*T,(P/np.mean(Vt*It)-1)*100))
    print('benar P',np.mean(Vt*It));rep('ideal');rep('offset -1.82mV',o=-1.82e-3);rep('offset 5mV',o=5e-3);rep('offset 5mV',o=5e-3);rep('gain+1%',g=.01);rep('skew 2.5us',dt=2.5e-6);rep('skew 10us',dt=10e-6)
    for ff in(1e3,1e5):
        print('jitter batas 1/2 LSB di f',ff,'FS sinus: %.3g ns'%(LSB/2/(2*np.pi*ff*.6)*1e9),'phase 2.5us %.3f deg'%(360*ff*2.5e-6), 'SNR jitter 1ns rms %.1f dB'%(-20*np.log10(2*np.pi*ff*1e-9)))
