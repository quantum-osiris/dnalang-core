import ast, math, re, json, pathlib, hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
def angle(s):
    def ev(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):return n.value
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="pi" and not n.args and not n.keywords:return math.pi
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -ev(n.operand)
        if isinstance(n,ast.BinOp):
            a,b=ev(n.left),ev(n.right)
            if isinstance(n.op,ast.Div):return a/b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
        raise ValueError("unsupported angle")
    return ev(ast.parse(s,mode="eval").body)
def parse(text):
    text=re.sub(r"//[^\n]*","",text)
    genes={}
    for m in re.finditer(r"gene\s+(\w+)\(([^)]*)\)\s+on\s+([^{}]+)\{([^{}]*)\}",text):
        name,params,qs,body=m.groups()
        if name in genes:raise ValueError("duplicate gene")
        genes[name]=([v.strip().split(":")[0] for v in params.split(",") if v.strip()], [v.strip() for v in qs.split(",")],body)
    genome=re.search(r"genome\s*\{([^{}]*)\}",text).group(1)
    ops=[]; width=0
    for line in genome.split(";"):
        if not line.strip():continue
        name,args,indices=re.fullmatch(r"\s*(\w+)\((.*)\)\s*@\s*\[([\d,\s]+)\]\s*",line).groups()
        params,qs,body=genes[name]; ids=list(map(int,indices.split(","))); values=[v.strip() for v in args.split(",") if v.strip()]
        if len(ids)!=len(qs) or len(set(ids))!=len(ids) or len(values)!=len(params):raise ValueError("binding")
        width=max(width,max(ids)+1); mapping=dict(zip(qs,ids))
        for op in body.split(";"):
            if not op.strip():continue
            gate,arg,targets=re.fullmatch(r"\s*(\w+)(?:\((.*)\))?\s+(.+?)\s*",op,re.S).groups()
            if gate=="cleave":targets=targets.split("->")[0]
            ix=[mapping[v.strip()] for v in targets.split(",")]
            if arg:
                for key,val in zip(params,values):arg=re.sub(r"\b"+key+r"\b","("+val+")",arg)
            ops.append((gate,arg,ix))
    return width,ops
def simulate(text):
    n,ops=parse(text)
    if not 1<=n<=16 or len(ops)>20000:raise ValueError("resource bound")
    state=np.zeros(2**n,complex);state[0]=1
    idx=np.arange(len(state)); measured=set()
    for g,a,q in ops:
        if g=="cleave":
            if len(q)!=1 or q[0] in measured:raise ValueError("measurement")
            measured.update(q);continue
        if g=="barrier":continue
        if measured.intersection(q):raise ValueError("mid-circuit reuse unsupported")
        if g=="bond":
            if len(q)!=2 or q[0]==q[1]:raise ValueError("CX")
            mask=(idx>>q[0])&1;state=state[idx^(mask<<q[1])];continue
        if len(q)!=1:raise ValueError("arity")
        if g=="helix":m=np.array([[1,1],[1,-1]])/math.sqrt(2)
        elif g=="x":m=np.array([[0,1],[1,0]])
        elif g=="twist":
            v=angle(a);m=np.diag([np.exp(-1j*v/2),np.exp(1j*v/2)])
        elif g=="splice":
            v=angle(a);m=np.array([[math.cos(v/2),-1j*math.sin(v/2)],[-1j*math.sin(v/2),math.cos(v/2)]])
        elif g=="echo" and a in ("X","Y"):m=np.array([[0,1],[1,0]]) if a=="X" else np.array([[0,-1j],[1j,0]])
        elif g=="wait":continue # ideal zero-noise only, timing not validated
        else:raise ValueError("unsupported "+g)
        lo=idx[(idx&(1<<q[0]))==0];hi=lo|(1<<q[0])
        x,y=state[lo].copy(),state[hi].copy()
        state[lo]=m[0,0]*x+m[0,1]*y;state[hi]=m[1,0]*x+m[1,1]*y
    if measured!=set(range(n)):raise ValueError("incomplete measurement")
    probs=abs(state)**2
    if abs(probs.sum()-1)>1e-10:raise ValueError("norm")
    return n,ops,probs
def summarize(path):
    n,ops,p=simulate(path.read_text());idx=np.arange(len(p))
    return dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),qubits=n,operations=len(ops),cx=sum(g=="bond" for g,a,q in ops),p_zero=float(p[0]),p_all_one=float(p[-1]),parity=float(sum(v*(-1)**int(i).bit_count() for i,v in enumerate(p))),z=[float(np.dot(p,1-2*((idx>>i)&1))) for i in range(n)],distribution={format(i,f"0{n}b"):float(v) for i,v in enumerate(p) if v>1e-12})
if __name__=="__main__":
    rows=[summarize(p) for d in ("original","advanced","expert") for p in sorted((ROOT/d).glob("*.dna"))]
    print(json.dumps(rows,indent=2,allow_nan=False))
