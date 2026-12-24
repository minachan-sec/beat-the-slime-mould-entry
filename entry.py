"""Beat the slime mould: design a railway from where people live.

Recipe: take the peaks plus the next most crowded spots as terminals, start
from their Delaunay/kNN graph, then greedily delete track whose removal costs
least in people-within-1km, peak-to-peak detour and bridge (cut-off) km per
km saved. Targets adapt to how densely people live (population-weighted
density and the share living in dense cells): denser cities get higher
coverage, lower detour and stronger anti-bridge penalties. Then relocate
non-peak junctions (Weiszfeld + population attraction), re-prune, add back
any shortcut that pays for itself, delete junctions that a reconnected
neighbour tree beats, try edge swaps, and repair until the coverage, detour
and cut-off targets are met.
Deterministic: fixed steps, no randomness, no clock.
"""
import json, math, os, sys
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_v]='1'
import numpy as np, time, sys
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist

def food(people,peaks,n,spacing):
    X=np.array(people,float); F=[list(p) for p in peaks]; Fa=np.array(F,float)
    for x in X[np.argsort(-X[:,2],kind='stable')]:
        if len(F)>=n: break
        if np.hypot(Fa[:,0]-x[0],Fa[:,1]-x[1]).min()>spacing:
            F.append([x[0],x[1]]); Fa=np.array(F,float)
    return np.array(F,float)

class Solver:
    def __init__(self,people,peaks,N=200,spacing=0.9,ct=0.80,dt=1.34,bpen=1.5,foodmode='dens',cut_t=0.03):
        self.bpen=bpen; self.cut_t=cut_t
        self.X=np.array(people,float); self.pop=self.X[:,2]; self.tot=self.pop.sum()
        self.P=food_cov(people,peaks,N,spacing) if foodmode=='cov' else food(people,peaks,N,spacing); self.n=len(self.P); self.npeak=len(peaks)
        self.ct=ct; self.dt=dt
        E=set()
        for t in Delaunay(self.P).simplices:
            for a,b in ((t[0],t[1]),(t[1],t[2]),(t[0],t[2])): E.add((min(a,b),max(a,b)))
        D=cdist(self.P,self.P); np.fill_diagonal(D,9e9)
        for i in range(self.n):
            for j in np.argsort(D[i])[:10]:
                if D[i,j]<9: E.add((min(i,int(j)),max(i,int(j))))
        self.E=sorted(E); self.m=len(self.E)
        self.elen=np.array([np.hypot(*(self.P[a]-self.P[b])) for a,b in self.E])
        self.active=np.ones(self.m,bool)
        self.build_cov()
        self.det=1.03; self.det_delta=np.zeros(self.m); self.bridge=0.0
        self.update_det()
    def build_cov(self):
        # covmat cells x edges bool; cell_edges list
        X=self.X[:,:2]; P=self.P[[e[0] for e in self.E]]; Q=self.P[[e[1] for e in self.E]]
        d=Q-P; L2=(d*d).sum(1); cov=np.zeros((len(X),self.m),bool)
        for i in range(0,len(X),800):
            x=X[i:i+800]
            t=np.clip(((x[:,None,:]-P[None])*d[None]).sum(2)/L2[None],0,1)
            proj=P[None]+t[:,:,None]*d[None]
            cov[i:i+800]=np.hypot(*(x[:,None,:]-proj).transpose(2,0,1))<=1.0
        self.covmat=cov
        self.cover_count=(cov[:,self.active]).sum(1) if self.active.any() else np.zeros(len(X),int)
        self.cell_edges=[np.where(cov[i])[0] for i in range(len(X))]
        self.edge_cells=[np.where(cov[:,j])[0] for j in range(self.m)]
        self.sole=np.zeros(self.m)
        sole_cells=np.where(self.cover_count==1)[0]
        for i in sole_cells:
            for j in self.cell_edges[i]:
                if self.active[j]: self.sole[j]+=self.pop[i]
    def coverage(self): return self.pop[self.cover_count>0].sum()/self.tot
    def length(self): return float(self.elen[self.active].sum())
    def adj(self):
        adj=[[] for _ in range(self.n)]
        for idx in np.where(self.active)[0]:
            a,b=self.E[idx]; adj[a].append((b,idx)); adj[b].append((a,idx))
        return adj
    def bridge_km(self,adj=None):
        # returns (bridge_km_separating_peaks, set bridge edge idx, connected_peaks)
        if adj is None: adj=self.adj()
        n=self.n; disc=[-1]*n; low=[0]*n; parent=[-1]*n; parent_edge=[-1]*n; bridges=set(); timer=[0]
        sys.setrecursionlimit(10000)
        def dfs(u):
            disc[u]=low[u]=timer[0]; timer[0]+=1
            for v,ei in adj[u]:
                if ei==parent_edge[u]: continue
                if disc[v]==-1:
                    parent[v]=u; parent_edge[v]=ei; dfs(v)
                    low[u]=min(low[u],low[v])
                    if low[v]>disc[u]: bridges.add(ei)
                else:
                    low[u]=min(low[u],disc[v])
        dfs(0)
        if any(disc[i]==-1 for i in range(self.npeak)): return 1e9,bridges,False
        # DSU excluding bridges
        par=list(range(n))
        def find(x):
            while par[x]!=x: par[x]=par[par[x]]; x=par[x]
            return x
        for idx in np.where(self.active)[0]:
            if idx in bridges: continue
            a,b=self.E[idx]; ra,rb=find(a),find(b)
            if ra!=rb: par[ra]=rb
        held={}
        for i in range(self.npeak): held[find(i)]=held.get(find(i),0)+1
        # bridge tree DP
        tree={}
        for idx in bridges:
            a,b=self.E[idx]; ra,rb=find(a),find(b)
            tree.setdefault(ra,[]).append((rb,idx)); tree.setdefault(rb,[]).append((ra,idx))
        total_peaks=sum(held.values()); low_km=0.0; seen=set()
        for root in list(tree):
            if root in seen: continue
            # collect component
            stack=[root]; comp=[]; seen.add(root); par2={root:-1}; order=[]
            while stack:
                u=stack.pop(); comp.append(u); order.append(u)
                for v,ei in tree.get(u,[]):
                    if v not in seen: seen.add(v); par2[v]=(u,ei); stack.append(v)
            tot=sum(held.get(u,0) for u in comp); below={u:held.get(u,0) for u in comp}
            for u in reversed(order):
                if par2[u]!=-1:
                    p,ei=par2[u]; below[p]+=below[u]
                    if 0<below[u]<tot: low_km+=self.elen[ei]
        return low_km,bridges,True
    def update_det(self):
        idx=np.where(self.active)[0]
        A=[self.E[i][0] for i in idx]; B=[self.E[i][1] for i in idx]; L=self.elen[idx]
        g=csr_matrix((np.r_[L,L],(np.r_[A,B],np.r_[B,A])),shape=(self.n,self.n))
        Dm,pre=dijkstra(g,indices=list(range(self.npeak)),return_predecessors=True)
        P=self.P; usage=np.zeros(self.m); wsum=np.zeros(self.m)
        edge_index={e:i for i,e in enumerate(self.E)}
        dist=cdist(P[:self.npeak],P[:self.npeak])
        iu=np.triu_indices(self.npeak,1)
        det=Dm[iu]/dist[iu]
        for i in range(self.npeak):
            par=pre[i]; order=np.argsort(-Dm[i])
            cnt=np.zeros(self.n); cnt[:self.npeak]=1.0; cnt[i]=0.0
            # weight by 1/dist to peak j approx: use cnt of peaks weighted
            w=np.zeros(self.n); w[:self.npeak]=1.0/np.maximum(dist[i],1.0); w[i]=0.0
            for u in order:
                p=par[u]
                if p>=0 and u!=i:
                    ei=edge_index[(min(p,u),max(p,u))]
                    usage[ei]+=cnt[u]; wsum[ei]+=w[u]
                    cnt[p]+=cnt[u]; w[p]+=w[u]
        self.det=float(np.mean(det)); self.Dm=Dm
        # alt endpoint distance approx for each active edge
        Dall=dijkstra(g)
        self.det_delta=np.zeros(self.m)
        npairs=self.npeak*(self.npeak-1)/2
        act_idx=idx
        # for speed: alt via neighbors of a/b in active graph
        adj=self.adj()
        for ei in act_idx:
            if usage[ei]==0: continue
            a,b=self.E[ei]; best=1e9
            for x,ej in adj[a]:
                if ej==ei: continue
                best=min(best,self.elen[ej]+Dall[x,b])
            for x,ej in adj[b]:
                if ej==ei: continue
                best=min(best,self.elen[ej]+Dall[x,a])
            extra=max(0.0,best-self.elen[ei])
            self.det_delta[ei]=extra*wsum[ei]/npairs
    def F(self):
        cov=self.coverage()
        return (self.length() + 3500*max(0,self.ct-cov) - 80*cov
                + 2500*max(0,self.det-self.dt) + 10*self.det + self.bpen*self.bridge)
    def remove(self,ei):
        self.active[ei]=False
        for i in self.edge_cells[ei]:
            if self.cover_count[i]==1:
                self.sole[ei]-=self.pop[i]
            self.cover_count[i]-=1
            if self.cover_count[i]==1:
                for j in self.cell_edges[i]:
                    if self.active[j]: self.sole[j]+=self.pop[i]
    def add(self,ei):
        for i in self.edge_cells[ei]:
            if self.cover_count[i]==1:
                for j in self.cell_edges[i]:
                    if self.active[j]: self.sole[j]-=self.pop[i]
            self.cover_count[i]+=1
            if self.cover_count[i]==1: self.sole[ei]+=self.pop[i]
        self.active[ei]=True
    def _bridgeF(self,bk,length):
        excess=max(0.0,bk-0.85*self.cut_t*max(length,1.0))
        return self.bpen*bk + 14.0*excess*excess/max(length,1.0)
    def prune(self,verbose=False):
        self.bridge,_,_=self.bridge_km()
        step=0; tabu=set()
        while True:
            cov=self.coverage()
            cov_val=min(20000,6000+80000*max(0,self.ct-cov)) if cov<self.ct else 80
            det_val=min(20000,6000+80000*max(0,self.det-self.dt)) if self.det>self.dt else 10
            # approx delta F for removal
            approx=np.full(self.m,1e18)
            act=np.where(self.active)[0]
            approx[act]=-self.elen[act] + cov_val*(self.sole[act]/self.tot) + det_val*self.det_delta[act]
            order=[ei for ei in act[np.argsort(approx[act])] if ei not in tabu]
            progressed=False
            for ei in order[:400]:
                if approx[ei]>=-0.02: break
                # exact bridge check
                self.active[ei]=False
                bk,_,conn=self.bridge_km()
                self.active[ei]=True
                if not conn:
                    tabu.add(ei); continue
                delta=approx[ei]+self._bridgeF(bk,self.length()-self.elen[ei])-self._bridgeF(self.bridge,self.length())
                # exact detour if near/above target
                if self.det>self.dt-0.10 and self.det_delta[ei]>0.0005:
                    self.remove(ei); old_det=self.det; self.update_det()
                    exact_delta=(-self.elen[ei] + cov_val*(self.sole[ei]/self.tot)*0  # cov already in approx; recompute below
                                 )
                    # recompute delta properly: approx had cov+det approx; replace det part
                    delta=approx[ei]-det_val*self.det_delta[ei] + (2500*max(0,self.det-self.dt)+10*self.det - (2500*max(0,old_det-self.dt)+10*old_det)) + self._bridgeF(bk,self.length()-self.elen[ei])-self._bridgeF(self.bridge,self.length())
                    if delta<0:
                        self.bridge=bk; progressed=True; step+=1; break
                    else:
                        self.add(ei); self.update_det(); tabu.add(ei); continue
                if delta<0:
                    self.remove(ei); self.bridge=bk; progressed=True; step+=1
                    if step%4==0: self.update_det()
                    if step%16==0: self.cleanup()
                    break
                else:
                    tabu.add(ei)
            if step%200==199: tabu={t for t in tabu if False}
            if not progressed:
                self.cleanup(); self.update_det()
                if verbose: print(' prune done len',round(self.length(),1),'cov',round(self.coverage(),4),'det',round(self.det,4),'bridge',round(self.bridge,2),'edges',int(self.active.sum()))
                break
    def metrics(self):
        self.cleanup(); self.update_det(); self.bridge,_,_=self.bridge_km()
        return dict(len=round(self.length(),1),cov=round(self.coverage(),4),det=round(self.det,4),cut=round(self.bridge/self.length(),4),edges=int(self.active.sum()))
    def output(self):
        # keep only nodes in peak component, remap
        adj=self.adj(); seen=set([0]); stack=[0]
        while stack:
            u=stack.pop()
            for v,ei in adj[u]:
                if v not in seen: seen.add(v); stack.append(v)
        nodes=sorted(seen); remap={u:i for i,u in enumerate(nodes)}
        links=[[remap[a],remap[b]] for idx in np.where(self.active)[0] for a,b in [self.E[idx]] if a in seen and b in seen]
        return {"nodes":[self.P[u].tolist() for u in nodes],"links":links,"peaks":[remap[i] for i in range(self.npeak)]}

def food_cov(people,peaks,n,spacing):
    X=np.array(people,float); F=[list(p) for p in peaks]
    # covered by discs around selected
    from scipy.spatial import cKDTree
    covered=np.zeros(len(X),bool)
    for f in F: covered |= np.hypot(X[:,0]-f[0],X[:,1]-f[1])<=1.0
    cand=np.argsort(-X[:,2])[:2500]
    # precompute neighbors within 1km for candidates
    tree=cKDTree(X[:,:2])
    neigh=tree.query_ball_point(X[cand,:2],1.0)
    Fa=np.array(F,float)
    while len(F)<n:
        best=None; bestgain=-1
        for ci,idx in enumerate(cand):
            x=X[idx]
            if np.hypot(Fa[:,0]-x[0],Fa[:,1]-x[1]).min()<=spacing: continue
            nb=np.array(neigh[ci]); gain=X[nb[~covered[nb]],2].sum() if len(nb) else 0
            if gain>bestgain: bestgain=gain; best=idx
        if best is None: break
        F.append([X[best,0],X[best,1]]); Fa=np.array(F,float)
        covered |= np.hypot(X[:,0]-X[best,0],X[:,1]-X[best,1])<=1.0
    return np.array(F,float)

# --- local search additions (monkey-patched methods) ---
def _relocate(self,passes=3):
    # move non-peak nodes: Weiszfeld toward neighbors + attraction to nearby sole/uncovered pop
    for _ in range(passes):
        adj=self.adj(); moved=0
        for u in range(self.npeak,self.n):
            nb=[v for v,ei in adj[u]]
            if len(nb)<2: continue
            old=self.P[u].copy()
            # candidate points: weiszfeld iterations, centroid of neighbors, pop-weighted nearby cells
            cands=[]
            x=old.copy()
            for _i in range(30):
                d=np.hypot(*(self.P[nb]-x).T); d=np.maximum(d,1e-6)
                x=(self.P[nb]/d[:,None]).sum(0)/(1/d).sum()
            cands.append(x); cands.append(self.P[nb].mean(0))
            # nearby cells within 1.6km, weight pop*(1+2 if uncovered)
            dd=np.hypot(self.X[:,0]-old[0],self.X[:,1]-old[1])
            sel=dd<1.6
            if sel.sum()>3:
                w=self.pop[sel]*(1+2*(self.cover_count[sel]==0))
                cands.append((self.X[sel,:2]*w[:,None]).sum(0)/w.sum())
            best=None; bestF=None
            base_len=sum(np.hypot(*(old-self.P[v])) for v in nb)
            for cand in cands:
                for alpha in (1.0,0.6,0.3):
                    new=old+(cand-old)*alpha
                    if np.hypot(*(new-old))<0.02: continue
                    if abs(new[0])>30 or abs(new[1])>30: continue
                    new_len=sum(np.hypot(*(new-self.P[v])) for v in nb)
                    # cov change approx: cells near old/new incident segments: recompute coverage of cells within 2.2km of u
                    cells=np.where(np.hypot(self.X[:,0]-old[0],self.X[:,1]-old[1])<2.6)[0]
                    # current covered by others: cover_count minus incident edges covering
                    inc=[ei for v,ei in adj[u]]
                    others=self.cover_count[cells]-self.covmat[np.ix_(cells,inc)].sum(1)
                    def cov_new(pt):
                        cov=others>0
                        for v in nb:
                            a,b=pt,self.P[v]; d=b-a; L2=(d*d).sum()
                            t=np.clip(((self.X[cells,:2]-a)*d).sum(1)/max(L2,1e-9),0,1)
                            proj=a+t[:,None]*d
                            cov|=np.hypot(*(self.X[cells,:2]-proj).T)<=1.0
                        return self.pop[cells][cov].sum()
                    gain=(cov_new(new)-cov_new(old))/self.tot
                    cov=self.coverage(); cov_val=min(20000,6000+80000*max(0,self.ct-cov)) if cov<self.ct else 80
                    dF=(new_len-base_len)-cov_val*gain
                    if bestF is None or dF<bestF: bestF=dF; best=new
            if best is not None and bestF<-0.03:
                self.P[u]=best; moved+=1
                # update elen + cov for incident edges: rebuild cov structures for incident edges only
                for v,ei in adj[u]:
                    self.elen[ei]=np.hypot(*(self.P[u]-self.P[v]))
                self._rebuild_cov_incident([ei for v,ei in adj[u]])
        if moved==0: break
    self.update_det(); self.bridge,_,_=self.bridge_km()

def _rebuild_cov_incident(self,edge_idxs):
    # remove old coverage contribution of active incident edges, recompute covmat column, re-add
    for ei in edge_idxs:
        if self.active[ei]: self.remove(ei)
    X=self.X[:,:2]
    for ei in edge_idxs:
        a,b=self.E[ei]; p,q=self.P[a],self.P[b]; d=q-p; L2=(d*d).sum()
        t=np.clip(((X-p)*d).sum(1)/max(L2,1e-9),0,1)
        proj=p+t[:,None]*d
        self.covmat[:,ei]=np.hypot(*(X-proj).T)<=1.0
        self.edge_cells[ei]=np.where(self.covmat[:,ei])[0]
    # cell_edges stale for these edges: rebuild entries for affected cells
    affected=set()
    for ei in edge_idxs: affected.update(self.edge_cells[ei].tolist())
    # also cells that used to be covered: unknown; rebuild cell_edges fully if needed (cheap-ish)
    self.cell_edges=[np.where(self.covmat[i])[0] for i in range(len(X))]
    for ei in edge_idxs:
        # add() uses cover_count/sole; but active flag currently False after remove; for inactive edges just leave
        pass
    for ei in edge_idxs:
        if not self.active[ei]:
            # was active before remove() set False; we need restore: track via caller? use _was_active
            if getattr(self,'_was_active',{}).get(ei): self.add(ei)

# fix relocate to record was_active
_orig_relocate=_relocate
def _relocate2(self,passes=3):
    # wrap _rebuild to know active state
    orig=self._rebuild_cov_incident
    def wrapped(edge_idxs):
        self._was_active={ei:bool(self.active[ei]) for ei in edge_idxs}
        orig(edge_idxs)
    self._rebuild_cov_incident=wrapped
    try: _orig_relocate(self,passes)
    finally: self._rebuild_cov_incident=orig

def _add_edges(self,rounds=3):
    self.refresh_inactive()
    for _ in range(rounds):
        cov=self.coverage(); cov_val=min(20000,6000+80000*max(0,self.ct-cov)) if cov<self.ct else 80
        det_val=min(20000,6000+80000*max(0,self.det-self.dt)) if self.det>self.dt else 10
        # cov gain per inactive edge: uncovered pop it covers
        unc=self.cover_count==0
        gain=(self.covmat[unc]*self.pop[unc,None]).sum(0)/self.tot if unc.any() else np.zeros(self.m)
        # det gain approx: shortcut between endpoints: current dist Dall[a,b] vs elen; usage unknown, approx by peak pairs through a/b
        idx=np.where(self.active)[0]
        g=csr_matrix((np.r_[self.elen[idx],self.elen[idx]],(np.r_[[self.E[i][0] for i in idx],[self.E[i][1] for i in idx]],np.r_[[self.E[i][1] for i in idx],[self.E[i][0] for i in idx]])),shape=(self.n,self.n))
        Dall=dijkstra(g)
        # peak pair distances
        best=None; bestdF=0
        inact=np.where(~self.active)[0]
        cand=[]
        for ei in inact:
            a,b=self.E[ei]
            if gain[ei]>0.0005 or (Dall[a,b]>1.25*self.elen[ei] and self.elen[ei]<7):
                cand.append(ei)
        cand=sorted(cand,key=lambda ei:self.elen[ei]-cov_val*gain[ei])[:120]
        for ei in cand:
            a,b=self.E[ei]
            if Dall[a,b]<=self.elen[ei]*1.05: 
                detgain=0
            else:
                # approx det improvement: pairs (i,j) where via a-b shorter
                via=np.minimum(Dall[:self.npeak,a][:,None]+self.elen[ei]+Dall[b,:self.npeak][None,:],
                               Dall[:self.npeak,b][:,None]+self.elen[ei]+Dall[a,:self.npeak][None,:])
                cur=Dall[:self.npeak,:self.npeak]
                imp=np.maximum(0,cur-via)
                P=self.P[:self.npeak]; dist=cdist(P,P); np.fill_diagonal(dist,1e9)
                detgain=(imp/dist).sum()/2/(self.npeak*(self.npeak-1)/2)
            dF=self.elen[ei]-cov_val*gain[ei]-det_val*detgain
            if dF<bestdF: bestdF=dF; best=ei
        if best is None: break
        self.add(best); self.update_det(); self.bridge,_,_=self.bridge_km()
        self.prune()

Solver.relocate=_relocate2
Solver._rebuild_cov_incident=_rebuild_cov_incident
Solver.add_edges=_add_edges

def _repair(self):
    # add edges until det<=dt and cov>=ct-0.005 and cut<=0.045, choosing best benefit/km each time
    for _ in range(60):
        self.update_det(); self.bridge,_,_=self.bridge_km()
        cov=self.coverage(); cut=self.bridge/max(self.length(),1)
        need_det=self.det>self.dt; need_cov=cov<self.ct-0.005; need_cut=cut>0.03
        if not (need_det or need_cov or need_cut): break
        idx=np.where(self.active)[0]
        g=csr_matrix((np.r_[self.elen[idx],self.elen[idx]],(np.r_[[self.E[i][0] for i in idx],[self.E[i][1] for i in idx]],np.r_[[self.E[i][1] for i in idx],[self.E[i][0] for i in idx]])),shape=(self.n,self.n))
        Dall=dijkstra(g)
        unc=self.cover_count==0
        gain=(self.covmat[unc]*self.pop[unc,None]).sum(0)/self.tot if unc.any() else np.zeros(self.m)
        P=self.P[:self.npeak]; dist=cdist(P,P); np.fill_diagonal(dist,1e9)
        best=None; bestscore=-1e18
        inact=np.where(~self.active)[0]
        # prefilter
        cand=[]
        for ei in inact:
            a,b=self.E[ei]
            if gain[ei]>0.0003 or Dall[a,b]>1.15*self.elen[ei]:
                cand.append(ei)
        for ei in cand:
            a,b=self.E[ei]; score=0.0
            if need_cov: score+=6000*gain[ei]
            if need_det and Dall[a,b]>self.elen[ei]:
                via=np.minimum(Dall[:self.npeak,a][:,None]+self.elen[ei]+Dall[b,:self.npeak][None,:],
                               Dall[:self.npeak,b][:,None]+self.elen[ei]+Dall[a,:self.npeak][None,:])
                imp=np.maximum(0,Dall[:self.npeak,:self.npeak]-via)
                detgain=(imp/dist).sum()/2/(self.npeak*(self.npeak-1)/2)
                score+=6000*detgain
            if need_cut:
                # edge connecting different bridge-components reduces bridge km along path; approx by Dall path bridge content unknown: use endpoint component diff
                score+=0.5*self.elen[ei] if Dall[a,b]>1.3*self.elen[ei] else 0
            score-=self.elen[ei]
            if score>bestscore: bestscore=score; best=ei
        if best is None: break
        self.add(best)
    self.update_det(); self.bridge,_,_=self.bridge_km()

Solver.repair=_repair

def _repair2(self):
    self.refresh_inactive()
    def pen(cov,det,bk,length):
        return (length + 20000*max(0,self.ct-0.005-cov) + 20000*max(0,det-self.dt)
                + self._bridgeF(bk,length) + 900*max(0,bk/max(length,1)-self.cut_t))
    for _ in range(50):
        self.update_det(); self.bridge,_,_=self.bridge_km()
        cov=self.coverage(); cut=self.bridge/max(self.length(),1)
        if self.det<=self.dt and cov>=self.ct-0.005 and cut<=self.cut_t: break
        base=pen(cov,self.det,self.bridge,self.length())
        idx=np.where(self.active)[0]
        g=csr_matrix((np.r_[self.elen[idx],self.elen[idx]],(np.r_[[self.E[i][0] for i in idx],[self.E[i][1] for i in idx]],np.r_[[self.E[i][1] for i in idx],[self.E[i][0] for i in idx]])),shape=(self.n,self.n))
        Dall=dijkstra(g)
        unc=self.cover_count==0
        gain=(self.covmat[unc]*self.pop[unc,None]).sum(0)/self.tot if unc.any() else np.zeros(self.m)
        cand=[]
        for ei in np.where(~self.active)[0]:
            a,b=self.E[ei]
            if gain[ei]>0.0003 or Dall[a,b]>1.12*self.elen[ei]:
                cand.append((-(6000*gain[ei]+2.0*max(0,Dall[a,b]-self.elen[ei])-self.elen[ei]),ei))
        cand=[ei for _,ei in sorted(cand)[:25]]
        best=None; bestpen=base-0.01
        for ei in cand:
            self.add(ei); self.update_det(); bk,_,conn=self.bridge_km()
            p=pen(self.coverage(),self.det,bk,self.length()) if conn else 1e18
            self.remove(ei)
            if p<bestpen: bestpen=p; best=ei
        if best is None: break
        self.add(best)
    self.update_det(); self.bridge,_,_=self.bridge_km()

Solver.repair=_repair2

def _fpen(self):
    self.cleanup(); self.update_det(); self.bridge,_,conn=self.bridge_km()
    if not conn: return 1e18
    cov=self.coverage(); cut=self.bridge/max(self.length(),1)
    return (self.length() + 20000*max(0,self.ct-cov) + 20000*max(0,self.det-self.dt)
            + self._bridgeF(self.bridge,self.length()) + 900*max(0,cut-self.cut_t))

def _snapshot(self):
    return (self.active.copy(),self.cover_count.copy(),self.sole.copy(),self.P.copy(),self.elen.copy())

def _restore(self,snap):
    self.active,self.cover_count,self.sole,self.P,self.elen=[x.copy() for x in snap]
    self.update_det(); self.bridge,_,_=self.bridge_km()

def _node_delete(self):
    self.refresh_inactive()
    edge_index={e:i for i,e in enumerate(self.E)}
    improved=True; rounds=0
    while improved and rounds<3:
        improved=False; rounds+=1
        adj=self.adj(); base=self._fpen()
        for u in range(self.npeak,self.n):
            nb=[v for v,ei in adj[u]]; inc=[ei for v,ei in adj[u]]
            if len(nb)<2 or len(nb)>5: continue
            # reconnect neighbors with MST over pool edges
            pairs=[]
            for i in range(len(nb)):
                for j in range(i+1,len(nb)):
                    e=(min(nb[i],nb[j]),max(nb[i],nb[j]))
                    if e in edge_index: pairs.append((self.elen[edge_index[e]],edge_index[e],nb[i],nb[j]))
            pairs.sort(); parent={v:v for v in nb}
            def find(x):
                while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
                return x
            chosen=[]
            for l,ei,a,b in pairs:
                if find(a)!=find(b): parent[find(a)]=find(b); chosen.append(ei)
            if len(chosen)<len(nb)-1: continue
            snap=self._snapshot()
            for ei in inc: self.remove(ei)
            for ei in chosen:
                if not self.active[ei]: self.add(ei)
            f=self._fpen()
            if f<base-0.05:
                base=f; improved=True; adj=self.adj()
            else:
                self._restore(snap)
    self.update_det(); self.bridge,_,_=self.bridge_km()

def _swap_search(self,trials=10):
    self.refresh_inactive()
    base=self._fpen()
    for _ in range(trials):
        # candidate inactive edges: shortcut potential or coverage gain
        idx=np.where(self.active)[0]
        g=csr_matrix((np.r_[self.elen[idx],self.elen[idx]],(np.r_[[self.E[i][0] for i in idx],[self.E[i][1] for i in idx]],np.r_[[self.E[i][1] for i in idx],[self.E[i][0] for i in idx]])),shape=(self.n,self.n))
        Dall=dijkstra(g)
        unc=self.cover_count==0
        gain=(self.covmat[unc]*self.pop[unc,None]).sum(0)/self.tot if unc.any() else np.zeros(self.m)
        cand=[]
        for ei in np.where(~self.active)[0]:
            a,b=self.E[ei]
            score=6000*gain[ei]+2.5*max(0,Dall[a,b]-self.elen[ei])-self.elen[ei]
            if score>-2: cand.append((-score,ei))
        cand=[ei for _,ei in sorted(cand)[:6]]
        best=None; bestf=base-0.05; bestsnap=None
        for ei in cand:
            snap=self._snapshot()
            self.add(ei); self.prune(); self.repair()
            f=self._fpen()
            if f<bestf: bestf=f; best=ei; bestsnap=self._snapshot()
            self._restore(snap)
        if best is None: break
        self._restore(bestsnap); base=bestf
    self.update_det(); self.bridge,_,_=self.bridge_km()

Solver._fpen=_fpen; Solver._snapshot=_snapshot; Solver._restore=_restore
Solver.node_delete=_node_delete; Solver.swap_search=_swap_search

def _cleanup(self):
    # deactivate track outside the peak component: scorer ignores it, so it
    # must not count toward internal length/coverage either
    adj=self.adj(); seen={0}; stack=[0]
    while stack:
        u=stack.pop()
        for v,ei in adj[u]:
            if v not in seen: seen.add(v); stack.append(v)
    for ei in np.where(self.active)[0]:
        a,b=self.E[ei]
        if a not in seen or b not in seen:
            self.remove(ei)
    return seen

Solver.cleanup=_cleanup

def _refresh_inactive(self):
    # inactive edges' geometry goes stale when junctions relocate; recompute
    # their lengths and coverage columns from current node positions
    inact=np.where(~self.active)[0]
    if len(inact)==0: return
    X=self.X[:,:2]
    P=self.P[[self.E[i][0] for i in inact]]; Q=self.P[[self.E[i][1] for i in inact]]
    self.elen[inact]=np.hypot(*(P-Q).T)
    d=Q-P; L2=(d*d).sum(1)
    cov=np.zeros((len(X),len(inact)),bool)
    for i in range(0,len(X),800):
        x=X[i:i+800]
        t=np.clip(((x[:,None,:]-P[None])*d[None]).sum(2)/np.maximum(L2[None],1e-9),0,1)
        proj=P[None]+t[:,:,None]*d[None]
        cov[i:i+800]=np.hypot(*(x[:,None,:]-proj).transpose(2,0,1))<=1.0
    self.covmat[:,inact]=cov
    for k,ei in enumerate(inact):
        self.edge_cells[ei]=np.where(cov[:,k])[0]
    self.cell_edges=[np.where(self.covmat[i])[0] for i in range(len(X))]

Solver.refresh_inactive=_refresh_inactive

def adapt(people):
    X=np.array(people,float); pop=X[:,2]
    pwd=float((pop*pop).sum()/max(pop.sum(),1.0))
    z=math.log2(max(pwd,500.0)/2000.0)
    share3k=float(pop[pop>=3000].sum()/max(pop.sum(),1.0))
    ct=min(0.79,max(0.65,max(0.70+0.035*z,0.62+0.18*share3k)-0.01))
    if share3k>0.6: ct=min(0.79,ct+0.01)
    dt=max(1.36,1.46-0.035*z)
    bpen=min(2.6,max(1.2,1.6+0.45*z))
    if float(pop.sum())<3.5e6:
        cut_t=0.12; bpen*=0.45; dt+=0.03; ct-=0.01*(1.0-share3k)
    else:
        cut_t=0.03
    return ct,dt,bpen,cut_t

def solve(people,peaks):
    ct,dt,bpen,cut_t=adapt(people)
    s=Solver(people,peaks,ct=ct,dt=dt,bpen=bpen,cut_t=cut_t)
    s.prune(); s.relocate(2); s.build_cov(); s.prune(); s.add_edges(1); s.relocate(1); s.build_cov(); s.prune(); s.repair()
    s.build_cov(); s.node_delete(); s.build_cov(); s.prune(); s.repair(); s.swap_search(3); s.build_cov(); s.repair()
    best=s._fpen(); snap=s._snapshot()
    for _ in range(2):
        s.relocate(1); s.build_cov(); s.prune(); s.add_edges(1); s.build_cov(); s.node_delete(); s.build_cov(); s.prune(); s.repair(); s.swap_search(2); s.build_cov(); s.repair()
        f=s._fpen()
        if f<best-0.05: best=f; snap=s._snapshot()
        else: s._restore(snap); break
    return s.output()

def fallback(people,peaks):
    P=np.array(peaks,float)
    E=set()
    for t in Delaunay(P).simplices:
        for a,b in ((t[0],t[1]),(t[1],t[2]),(t[0],t[2])): E.add((min(a,b),max(a,b)))
    return {"nodes":P.tolist(),"links":[list(e) for e in sorted(E)],"peaks":list(range(len(P)))}

if __name__=="__main__":
    city=json.load(open(sys.argv[1]))
    try:
        net=solve(city["people"],city["peaks"])
        if len(net["peaks"])!=len(city["peaks"]) or not net["links"]:
            raise ValueError("bad network")
    except Exception:
        net=fallback(city["people"],city["peaks"])
    json.dump(net,open(sys.argv[2],"w"))
