"""Bab 12: model PLL-01 independen (bukan ngspice). Butuh python3, numpy, gcc. Jalankan: python3 bab12_model_pll.py"""
TUNE="""2.000000000000000111e-01 1.773984447123555412e+02
4.000000000000000222e-01 1.775202865745490328e+02
5.000000000000000000e-01 1.784565153224548339e+02
5.999999999999999778e-01 1.813328691211883381e+02
6.999999999999999556e-01 1.856643367030172271e+02
8.000000000000000444e-01 1.906915447941113086e+02
9.000000000000000222e-01 1.960545588468541496e+02
1.000000000000000000e+00 2.015916060480707017e+02
1.100000000000000089e+00 2.072111554197631733e+02
1.199999999999999956e+00 2.128040810715451414e+02
1.300000000000000044e+00 2.176276195564531122e+02
1.399999999999999911e+00 2.198985783776806500e+02
1.500000000000000000e+00 2.206423737942169794e+02
1.600000000000000089e+00 2.209269032410860518e+02
"""
CSRC=r"""// PLL-01 model independen: ./pll T R C C2 Iup Idn sigma_ref c_vco v0 seed fscale tskip out
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
static double g(){double u=drand48()+1e-300,v=drand48();return sqrt(-2*log(u))*cos(2*M_PI*v);}
static double V[]={.2,.4,.5,.6,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.5,1.6},F[14];
static double fv(double v){if(v<=V[0])return F[0];for(int i=1;i<14;i++)if(v<V[i])return F[i-1]+(F[i]-F[i-1])*(v-V[i-1])/(V[i]-V[i-1]);return F[13];}
int main(int n,char**a){double T=atof(a[1]),R=atof(a[2]),C=atof(a[3]),C2=atof(a[4]),Iu=atof(a[5]),Id=atof(a[6]),sr=atof(a[7]),cv=atof(a[8]),v0=atof(a[9]);srand48(atoi(a[10]));double fs=atof(a[11]),ts=atof(a[12]);FILE*o=fopen(a[13],"wb");
 FILE*q=fopen("tune.txt","r");double x;for(int i=0;i<14;i++)if(fscanf(q,"%lf %lf",&x,&F[i])!=2)return 1;
 double dt=1e-10,vz=v0,vc=v0,ph=0,tr=50e-9+sr*g(),tu=1e9,td=1e9,toff=1e9,trs=1.15e-9;long k=0,kr=0;int div=0;double sq=sqrt(cv*dt)/(2*M_PI);
 for(long i=0;i<(long)(T/dt);i++){double t=i*dt;
  double f=fv(vc)*1e6*fs,p2=ph+f*dt+(cv>0?sq*g():0);
  if(p2>=1){double te=t+dt*(1-ph)/(p2-ph);p2-=1;k++;if(++div==20){div=0;if(td>1e8)td=te;}
    if(te>ts){double w[2]={te,vc};fwrite(w,8,2,o);}}
  ph=p2;
  if(tr<t+dt){if(tu>1e8)tu=tr;kr++;tr=50e-9+kr*1e-7+sr*g();}
  if(tu<1e8&&td<1e8&&toff>1e8)toff=fmax(tu,td)+trs;
  double hi=fmin(t+dt,toff),wu=fmax(0,hi-fmax(t,tu)),wd=fmax(0,hi-fmax(t,td));
  if(vc>1.75)wu=0; if(vc<.05)wd=0;
  double qn=Iu*wu-Id*wd,ir=(vc-vz)/R;
  vc+=(qn-ir*dt)/C2;vz+=ir*dt/C;
  if(toff<=t+dt){tu=td=toff=1e9;}
 }
 fclose(o);return 0;}
"""
import subprocess
open("tune.txt","w").write(TUNE);open("pll.c","w").write(CSRC);subprocess.run(["gcc","-O3","pll.c","-o","pll","-lm"],check=True)
import numpy as np,subprocess
def sim(T=16e-6,R=12e3,C=100e-12,C2=10e-12,Iu=48.75e-6,Id=50.25e-6,sr=0,cv=0,v0=.5,seed=1,fs=1,ts=0,n='o.bin'):
    subprocess.run(['./pll']+[repr(float(x)) if i!=9 else str(seed) for i,x in enumerate((T,R,C,C2,Iu,Id,sr,cv,v0,seed,fs,ts))]+[n],check=True);return np.fromfile(n).reshape(-1,2)
def st(d,T):
    e=d[:,0];f=20/(e[20:]-e[:-20]);t=e[10:-10];b=np.where(abs(f/200e6-1)>1e-3)[0];L=t[b[-1]+1]*1e6 if b[-1]+1<len(t) else np.nan
    ee=e[e>T-3e-6];k=np.arange(len(ee));p=np.polyfit(k,ee,1);x=ee-np.polyval(p,k);m=len(x)//20*20;s=2*abs(np.mean(x[:m]*np.exp(-2j*np.pi*np.arange(m)/20)))
    return 'lock %.2f us f %.2f vcmax %.3f TIEpp %.1f ps spur %.3f ps %.1f dBc'%(L,1e-6/p[0],d[:,1].max(),np.ptp(x)*1e12,s*1e12,20*np.log10(np.pi*200e6*s+1e-30))
if __name__=='__main__':
    print('base',st(sim(),16e-6)); print('atas',st(sim(v0=1.4),16e-6)); print('R2k 12us',st(sim(T=12e-6,R=2e3),12e-6));print('R2k 60us',st(sim(T=60e-6,R=2e3),60e-6))
    print('I*.8',st(sim(fs=166.4/196.1),16e-6)); print('I*.9',st(sim(fs=181.4/196.1),16e-6)); print('mm20',st(sim(Iu=48.75e-6*1.2),16e-6)); print('mm20 C2 30p',st(sim(Iu=48.75e-6*1.2,C2=30e-12),16e-6))
    w=lambda f:2j*np.pi*f
    def lin(R,C,C2,I=49.5e-6,K=55.7e6,N=20):
        f=np.logspace(3,7.5,40000);s=w(f);Z=(1+s*R*C)/(s*(C+C2)*(1+s*R*C*C2/(C+C2)));L=I/(2*np.pi)*Z*2*np.pi*K/(s*N);i=np.where(abs(L)<1)[0][0];wn=np.sqrt(I*K/(N*C))
        H=L/(1+L);return 'fn %.0fk zeta %.3f fc %.0fk PM %.1f PM-delay %.1f peak %.2f dB'%(wn/2/np.pi/1e3,R/2*C*wn,f[i]/1e3,180+np.degrees(np.angle(L[i])),180+np.degrees(np.angle(L[i]))-180*f[i]/1e7,20*np.log10(abs(H).max())),f,L
    for a in((12e3,100e-12,.001e-12),(12e3,100e-12,10e-12),(2e3,100e-12,10e-12),(12e3,100e-12,30e-12)): print(a,lin(*a)[0])
    # jitter vs bandwidth: skala I tetap; R*b, C/b^2, C2/b^2
    cv=200*2*np.pi**2
    def tie(d):
        e=d[:,0];x=e-np.arange(len(e))*5e-9;return (x-x.mean()).std()*1e12
    for b in(.25,.5,1,2,4):
        k=dict(T=2.05e-3,R=12e3*b,C=100e-12/b**2,C2=10e-12/b**2,ts=.05e-3 if b>=1 else .15e-3,v0=.97)
        print(b,lin(k['R'],k['C'],k['C2'])[0],'| ref 5ps: %.1f VCO: %.1f total %.1f  ref x2 %.1f vco x2 %.1f'%(tie(sim(sr=5e-12,**k)),tie(sim(cv=cv,**k)),tie(sim(sr=5e-12,cv=cv,**k)),tie(sim(sr=1e-11,cv=cv,**k)),tie(sim(sr=5e-12,cv=4*cv,**k))),flush=True)
    d=sim(T=2.05e-3,ts=.05e-3,v0=.97,sr=5e-12,cv=cv);p=np.diff(d[:,0]);print('period jitter %.2f ps, c2c %.2f ps, mean f %.6f'%(p.std()*1e12,np.diff(p).std()*1e12,1e-6/p.mean()),'fase noise:')
    e=d[:,0];x=(e-np.arange(len(e))*5e-9);x-=x.mean();ph=x*2*np.pi*200e6;m=2**15;W=np.hanning(m);S=np.mean([abs(np.fft.rfft(ph[i:i+m]*W))**2 for i in range(0,len(ph)-m,m)],0)*2/(200e6*(W**2).sum());fr=np.fft.rfftfreq(m,5e-9)
    for q in(2e4,1e5,3e5,1e6,3e6): j=(fr>q*.8)&(fr<q*1.25);print('%.0e Hz L=%.1f dBc/Hz'%(q,10*np.log10(S[j].mean()/2)))
    for s in(tie(d),): 
        for fi in(1e3,1e5,1e6): print('fin',fi,'SNR jitter %.1f dB'%(-20*np.log10(2*np.pi*fi*s*1e-12)))
