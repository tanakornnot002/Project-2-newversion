"""ARL ของ EWMA-p ด้วยลูกโซ่มาร์คอฟ (Brook-Evans) แบบขีดจำกัดแปรตามเวลา ใช้ตรวจผลมอนติคาร์โล
เขียนโดยผู้ตรวจรอบที่ 1 (16 ธ.ค. 2569) 4,001 สถานะ; ใช้ h_t แปรตามเวลาถึง t = 399 แล้วใช้ h ที่ t = 399
ใช้: python3 p2-arl-markov-2026-12-16-v1.py p0,p,lam,L,side,m ...
"""
import numpy as np, sys
from scipy.stats import binom
from scipy import sparse
N=100
def arl_chain(p0,p,lam,L,side,m=4001,tmax=60000,tol=1e-13):
    sig=np.sqrt(p0*(1-p0)/N); hinf=L*sig*np.sqrt(lam/(2-lam))
    lo,hi=p0-hinf,p0+hinf; w=(hi-lo)/m; c=lo+(np.arange(m)+0.5)*w
    k=np.arange(N+1); pk=binom.pmf(k,N,p)
    def ht(t): return L*sig*np.sqrt(lam/(2-lam)*(1-(1-lam)**(2*t)))
    # transitions from each state (values, not yet checked against limits)
    znext=(1-lam)*c[:,None]+lam*k[None,:]/N  # m x 101
    # first step exact from Z0=p0
    z1=(1-lam)*p0+lam*k/N; h1=ht(1)
    ok=(z1-p0<=h1)&((p0-z1<=h1) if side=="two" else True)
    v=np.zeros(m)
    idx=np.clip(np.floor((z1-lo)/w).astype(int),0,m-1)
    inside=(z1>=lo)&(z1<hi)
    np.add.at(v,idx[ok&inside],pk[ok&inside])
    # states below lo for upper-sided: need lower region too -> handle by extending grid for upper
    arl=1.0+0  # P(RL>=1)=1
    surv=v.sum(); arl+=surv; t=1
    cols=np.clip(np.floor((znext-lo)/w).astype(int),0,m-1); rows=np.repeat(np.arange(m),N+1)
    while surv>tol and t<tmax:
        t+=1; hh=ht(t)
        okm=(znext-p0<=hh)&((p0-znext<=hh) if side=="two" else True)&(znext>=lo)
        P=sparse.csr_matrix((np.where(okm,pk[None,:],0).ravel(),(rows,cols.ravel())),shape=(m,m)) if t<400 else P
        v=P.T@v; surv=v.sum(); arl+=surv
    return arl
def arl_chain_upper(p0,p,lam,L,m=4001,lowfac=6):
    # upper-sided: Z can wander below p0-hinf; extend grid downward to p0 - lowfac*hinf (Z>=0 anyway)
    sig=np.sqrt(p0*(1-p0)/N); hinf=L*sig*np.sqrt(lam/(2-lam))
    lo=max(0.0,p0-lowfac*hinf); hi=p0+hinf; w=(hi-lo)/m; c=lo+(np.arange(m)+0.5)*w
    k=np.arange(N+1); pk=binom.pmf(k,N,p)
    ht=lambda t: L*sig*np.sqrt(lam/(2-lam)*(1-(1-lam)**(2*t)))
    znext=(1-lam)*c[:,None]+lam*k[None,:]/N
    cols=np.clip(np.floor((znext-lo)/w).astype(int),0,m-1); rows=np.repeat(np.arange(m),N+1)
    z1=(1-lam)*p0+lam*k/N; ok=z1-p0<=ht(1)
    v=np.zeros(m); np.add.at(v,np.clip(np.floor((z1[ok]-lo)/w).astype(int),0,m-1),pk[ok])
    arl=1+v.sum(); t=1; surv=v.sum()
    while surv>1e-13 and t<60000:
        t+=1
        if t<400:
            okm=znext-p0<=ht(t)
            P=sparse.csr_matrix((np.where(okm,pk[None,:],0).ravel(),(rows,cols.ravel())),shape=(m,m))
        v=P.T@v; surv=v.sum(); arl+=surv
    return arl
if __name__ == "__main__":
  for a in sys.argv[1:]:
    p0,p,lam,L,side,m=a.split(","); p0,p,lam,L,m=float(p0),float(p),float(lam),float(L),int(m)
    r=arl_chain(p0,p,lam,L,side,m) if side=="two" else arl_chain_upper(p0,p,lam,L,m)
    print(a,"ARL_chain=%.3f"%r,flush=True)
