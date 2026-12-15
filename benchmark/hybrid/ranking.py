"""Average ordinal coverage ranks. The lowest value wins."""
import math

def midranks(values):
    if not values or not all(map(math.isfinite,values)):
        raise ValueError('expected finite coverage values')
    order=sorted(range(len(values)),key=values.__getitem__)
    ranks=[0.0]*len(order)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:
            j+=1
        for k in order[i:j]:
            ranks[k]=(i+1+j)/2
        i=j
    return ranks

def combine(ids,a,b):
    if len(set(ids))!=len(ids) or len(a)!=len(ids) or len(b)!=len(ids):
        raise ValueError('unaligned candidates')
    scores=[(x+y)/2 for x,y in zip(midranks(a),midranks(b))]
    winner=min(range(len(ids)),key=lambda i:(scores[i],ids[i]))
    return scores,ids[winner]
