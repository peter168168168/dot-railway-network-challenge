"""Population-guided resilient railway. No location metadata or rail data used."""
import json, sys, math
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import floyd_warshall, minimum_spanning_tree
import networkx as nx

def main(data):
    peaks=np.asarray(data['peaks'],float); pop=np.asarray(data['people'],float)
    X,W=pop[:,:2],pop[:,2]; total=W.sum(); n=len(peaks)
    # Use a robust set of short geometric connections as a candidate backbone.
    D=cdist(peaks,peaks); pairs=np.triu_indices(n,1)
    E=set()
    for tri in Delaunay(peaks).simplices:
        for a,b in zip(tri,np.roll(tri,1)):
            E.add(tuple(sorted((int(a),int(b)))))
    for i in range(n):
        for j in np.argsort(D[i])[1:6]: E.add(tuple(sorted((i,int(j)))))
    G=nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(sorted(E))
    def det(E):
        A=np.zeros((n,n))
        for i,j in E: A[i,j]=A[j,i]=D[i,j]
        dd=floyd_warshall(A,directed=False)
        return np.mean(dd[pairs]/D[pairs])
    def cover(a,b):
        d=b-a
        r=np.clip((X-a)@d / max(1e-12,float(d@d)),0,1)
        v=X-a-r[:,None]*d
        return np.sum(v*v,axis=1) <= .995**2
    C={e:cover(peaks[e[0]],peaks[e[1]]) for e in E}
    # Use path redundancy, detour and useful population coverage to prune.
    def prune(limit, benefit):
        H=G.copy(); remaining=set(E)
        hits=np.sum([C[e] for e in sorted(remaining)],axis=0)
        while True:
            options=sorted(remaining,key=lambda e:(D[e]/(1+benefit*float(W[(hits==1)&C[e]].sum())/100000),e),reverse=True)
            removed=False
            for e in options:
                a,b=e
                if H.degree(a)<=2 or H.degree(b)<=2:continue
                H.remove_edge(*e)
                if nx.is_connected(H) and not list(nx.bridges(H)) and det(remaining-{e})<limit:
                    remaining.remove(e);hits-=C[e];removed=True;break
                H.add_edge(*e)
            if not removed:break
        return remaining,hits
    compact=[]
    for lev in (1.30,1.38):
        for benefit in (0.,2.):
            es,hits=prune(lev,benefit)
            length=sum(D[e] for e in sorted(es))
            p=float(W[hits>0].sum()/total)
            compact.append((length+max(0.,.76-p)*total/35000.,sorted(es)))
    es=min(compact,key=lambda x:x[0])[1]
    nodes=peaks.tolist(); links=[]; covered=np.zeros(len(X),bool)
    # Split existing lines for branch connections without changing length or topology.
    for a,b in es:
        covered|=C[(a,b)]; steps=max(1,int(math.ceil(D[a,b]/3.5)))
        prev=a
        for k in range(1,steps):
            cur=len(nodes);nodes.append((peaks[a]+(peaks[b]-peaks[a])*k/steps).tolist())
            links.append([prev,cur]);prev=cur
        links.append([prev,b])
    # Candidate neighborhood extensions cover the densest unserved portions.
    # Balance direct coverage against mileage while maintaining all peak cycles.
    target=.76
    for _ in range(100):
        if W[covered].sum()>=target*total:break
        remaining=np.flatnonzero(~covered)
        if not len(remaining):break
        nn=np.asarray(nodes,float)
        tree=cKDTree(nn)
        _,near=tree.query(X[remaining],k=min(3,len(nn)))
        density=cKDTree(X).query_ball_point(X[remaining],2.4)
        importance=np.array([W[l][~covered[l]].sum() for l in density])
        chosen=remaining[np.argsort(importance,kind='stable')[-75:]]
        _,near=tree.query(X[chosen],k=min(3,len(nn)))
        best=None
        for j,row in zip(chosen,near):
            for i in np.atleast_1d(row):
                d=float(np.linalg.norm(nn[i]-X[j]))
                if d<.1:continue
                mask=cover(nn[i],X[j]); gain=float(W[mask&~covered].sum())
                key=(gain/(d+.5),gain,-d,-int(i),-int(j))
                if best is None or key>best[0]:best=(key,int(i),int(j),mask)
        if best is None or best[0][1]<=0:break
        _,i,j,mask=best; k=len(nodes);nodes.append(X[j].tolist());links.append([i,k]);covered|=mask
    return {'nodes':nodes,'links':links,'peaks':list(range(n))}

if __name__=='__main__':
    with open(sys.argv[1]) as f: d=json.load(f)
    with open(sys.argv[2],'w') as f: json.dump(main(d),f)
