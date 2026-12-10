"""Published GPT-4.1 answers set against the rebuilt labels. A size of the effect, not a rerun:
the 1,022 items were drawn on the first panel, so 72 newly contested quarters have no answer."""
import json, random, sys, collections
sys.path.insert(0,'.')
from quorum.adapters.sovereign_history import load_items
from quorum.forward import settled_verdicts
random.seed(0)
V={}
for name,d in (('v1','data/history_raw_v1'),('v2','data/history_raw')):
    it=load_items(d); V[name]=({i.item_id:i for i in it}, settled_verdicts(it))
runs={k:{p['item_id']:p for p in json.load(open(f))['predictions']} for k,f in (('blind','hist_gpt_blind.json'),('undated','hist_gpt_undated.json'),('named','hist_gpt_named.json'))}
def boot(rows, stat, n=4000):
    g=collections.defaultdict(list)
    for r in rows: g[r[0][:3]].append(r)
    ks=list(g); out=[]
    for _ in range(n):
        s=[]
        for _ in ks: s+=g[random.choice(ks)]
        v=stat(s)
        if v is not None: out.append(v)
    out.sort(); return (out[int(.025*len(out))], out[int(.975*len(out))]) if out else (None,None)
def acc(rows):
    c=[r for r in rows if r[1] is not None]
    return 100*sum(1 for r in c if r[1]==r[2])/len(c) if c else None
def f(x): return 'n/a' if x is None else f'{x:.1f}'
for pan in ('v1','v2'):
    items,settled=V[pan]
    print(f'\n=== labels: {pan}  items {len(items)}  contested {sum(1 for i in items.values() if i.agreement!="unanimous")}  settled {len(settled)}')
    for k,pr in runs.items():
        con=[(i,p['label'],items[i].majority_label) for i,p in pr.items() if i in items and items[i].agreement=='majority']
        allc=[(i,p['label'],None) for i,p in pr.items() if i in items and items[i].agreement!='unanimous']
        a=acc(con); lo,hi=boot(con,acc)
        const=100*sum(1 for r in con if r[1] is not None and r[2]==0)/max(1,sum(1 for r in con if r[1] is not None))
        ab=lambda rows: 100*sum(1 for r in rows if r[1] is None)/len(rows) if rows else None
        al,ah=boot(allc,ab)
        fw=[(i,p['label'],settled[i]) for i,p in pr.items() if i in settled]
        fa=acc(fw); fl,fh=boot(fw,acc)
        fconst=100*sum(1 for r in fw if r[1] is not None and r[2]==0)/max(1,sum(1 for r in fw if r[1] is not None))
        # matched: majority vs model on items both have (majority exists, model committed)
        m=[(i,p['label'],settled[i],items[i].majority_label) for i,p in pr.items() if i in settled and p['label'] is not None and items[i].majority_label is not None]
        gap=lambda rows: (100*sum(1 for r in rows if r[3]==r[2])/len(rows)-100*sum(1 for r in rows if r[1]==r[2])/len(rows)) if rows else None
        gl,gh=boot(m,gap)
        mm=100*sum(1 for r in m if r[3]==r[2])/len(m); mo=100*sum(1 for r in m if r[1]==r[2])/len(m)
        print(f' {k:8s} contested acc {f(a)} [{f(lo)},{f(hi)}] n={sum(1 for r in con if r[1] is not None)} const-IG {const:.1f} | abstain on contested {f(ab(allc))} [{f(al)},{f(ah)}] n={len(allc)} | forward {f(fa)} [{f(fl)},{f(fh)}] n={sum(1 for r in fw if r[1] is not None)} const-IG {fconst:.1f} | matched maj {mm:.1f} vs model {mo:.1f} n={len(m)} gap {f(gap(m))} [{f(gl)},{f(gh)}]')
    b=runs['blind']; nmd=runs['named']
    pair=[(i,b[i]['label'],nmd[i]['label']) for i in b if i in nmd and i in items and items[i].agreement!='unanimous']
    d=lambda rows: 100*(sum(1 for r in rows if r[1] is None)-sum(1 for r in rows if r[2] is None))/len(rows) if rows else None
    lo,hi=boot(pair,d)
    print(f' abstention gap blind minus named on contested: {f(d(pair))} [{f(lo)},{f(hi)}] n={len(pair)}')
    maj=[(i,items[i].majority_label,settled[i]) for i in settled if items[i].majority_label is not None]
    lo,hi=boot(maj,acc)
    print(f' agencies majority vs settled, whole panel: {f(acc(maj))} [{f(lo)},{f(hi)}] n={len(maj)}; constant IG {100*sum(1 for r in maj if r[2]==0)/len(maj):.1f}')
