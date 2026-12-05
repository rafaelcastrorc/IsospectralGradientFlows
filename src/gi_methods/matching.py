"""Shared exact verification and colour refinement."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import _reference as ref

def permutation_matrix(p, n):
    """Adapt Ronghan's index vector to main's permutation-matrix interface."""
    if p is None:
        return None
    indices = np.asarray(p)
    if (indices.shape != (n,) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= n)):
        return None
    return np.eye(n, dtype=np.float32)[indices]

def verify(a,b,p):
    return ref.verify_permutation(a,b,permutation_matrix(p,len(a)))

def round_scores(s):return ref.round_scores(s).argmax(-1)

def joint_blocks(a,b,anchors=()):
    n=len(a)
    if len({i for i,j in anchors})!=len(anchors) or len({j for i,j in anchors})!=len(anchors):return None
    if any(not(0<=i<n and 0<=j<n) for i,j in anchors):raise ValueError('Anchor index')
    neighbors=[np.flatnonzero(row) for row in a]+[n+np.flatnonzero(row) for row in b]
    colors=np.zeros(2*n,dtype=int)
    for label,(i,j) in enumerate(anchors,1):colors[i]=colors[n+j]=label
    old=len(set(colors))
    while True:
        sig=[(int(colors[i]),tuple(sorted(colors[j] for j in adj))) for i,adj in enumerate(neighbors)]
        vocabulary={s:k for k,s in enumerate(sorted(set(sig)))}
        colors=np.array([vocabulary[s] for s in sig]);new=len(vocabulary)
        if new==old:break
        old=new
    ca,cb=colors[:n],colors[n:]
    if not np.array_equal(np.bincount(ca,minlength=new),np.bincount(cb,minlength=new)):return None
    return [(np.flatnonzero(ca==c),np.flatnonzero(cb==c)) for c in range(new)]

def constrained_round(s,blocks):
    if blocks is None:return None
    p=np.full(len(s),-1,dtype=int)
    for ii,jj in blocks:
        p[ii]=jj[linear_sum_assignment(-s[np.ix_(ii,jj)])[1]]
    if not np.array_equal(np.sort(p),np.arange(len(s))):raise AssertionError('Decoder not bijective')
    return p

def _ambiguous(blocks):
    cells=[(ii,jj) for ii,jj in blocks if len(ii)>1]
    return min(cells,key=lambda item:(len(item[0]),int(item[0][0]))) if cells else None

def _rank(columns,scores,row,random):
    if random is not None:return random.permutation(columns)
    return columns[np.argsort(-scores[row,columns],kind='stable')]
