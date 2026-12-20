# Offline audit for the supplied trusted-size legacy archive; not a general untrusted archive parser.
import zipfile, sys, json, io, base64, zlib, collections, hashlib
import numpy as np
z=zipfile.ZipFile(sys.argv[1])
sha=lambda b:hashlib.sha256(b).hexdigest()
audit=[]
for n in z.namelist():
 if not n.endswith('-result.json'):continue
 try:
  obj=json.loads(z.read(n)); pubs=obj['__value__']['pub_results']; rec=[]
  for pub in pubs:
   fields=pub['__value__']['data']['__value__']['fields']
   for reg,field in fields.items():
    if field['__type__']!='BitArray':raise ValueError('unsupported field')
    b=field['__value__']; bits=b['num_bits']; raw=zlib.decompress(base64.b64decode(b['array']['__value__'],validate=True))
    a=np.load(io.BytesIO(raw),allow_pickle=False)
    if a.dtype!=np.uint8 or a.ndim!=2 or a.shape[1]!=(bits+7)//8:raise ValueError('shape')
    counts=collections.Counter(format(int.from_bytes(bytes(row),'big'),f'0{bits}b') for row in a)
    if any(len(k)!=bits for k in counts):raise ValueError('padding')
    rec.append(dict(register=reg,bits=bits,shots=a.shape[0],counts=dict(counts),legacy_byte_count=len(raw)))
  audit.append(dict(file=n,sha256=sha(z.read(n)),registers=rec))
 except Exception as e:audit.append(dict(file=n,error=str(e)))

print(json.dumps(audit,indent=2))
