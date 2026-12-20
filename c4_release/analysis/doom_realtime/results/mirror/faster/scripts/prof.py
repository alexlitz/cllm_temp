import sys,subprocess,collections
f=sys.argv[1]; binp=sys.argv[2]
pcs=[int(x,16) for x in open(f).read().split()]
maps=[l.split() for l in open(f+'.maps')]
segs=[]
for m in maps:
    if len(m)>=6 and m[5].endswith(binp.split('/')[-1]):
        lo,hi=[int(x,16) for x in m[0].split('-')]; off=int(m[2],16); segs.append((lo,hi,off))
rel=[];other=0
for p in pcs:
    for lo,hi,off in segs:
        if lo<=p<hi: rel.append(p-lo+off); break
    else: other+=1
c=collections.Counter(rel)
addrs=sorted(c)
out=subprocess.run(['addr2line','-e',binp,'-i','-f','-C']+[hex(a) for a in addrs],capture_output=True,text=True).stdout.split('\n')
# with -i, variable lines per address: rerun individually is slow; use non -i for innermost
out=subprocess.run(['addr2line','-e',binp,'-f','-C']+[hex(a) for a in addrs],capture_output=True,text=True).stdout.split('\n')
byline=collections.Counter(); byfn=collections.Counter()
for i,a in enumerate(addrs):
    fn=out[2*i]; ln=out[2*i+1].split('/')[-1]
    byline[ln]+=c[a]; byfn[fn[:80]]+=c[a]
N=len(pcs)
print('samples',N,'outside bin',other)
for k,v in byline.most_common(int(sys.argv[3]) if len(sys.argv)>3 else 40): print(f'{100*v/N:5.1f}% {k}')
print('--- by function')
for k,v in byfn.most_common(15): print(f'{100*v/N:5.1f}% {k}')
