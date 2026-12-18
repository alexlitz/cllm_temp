# categorized smaps sampler: heap, small anon (malloc arenas, <=64MB), big anon (flat memories), nvidia, files
import sys,time,os
pid=int(sys.argv[1]); out=open(sys.argv[2],'w'); iv=float(sys.argv[3]) if len(sys.argv)>3 else 15
while os.path.exists(f'/proc/{pid}'):
    try:
        c={}; cur=None
        for line in open(f'/proc/{pid}/smaps'):
            p=line.split()
            if '-' in p[0] and not p[0].endswith(':'):
                a,b=[int(x,16) for x in p[0].split('-')]; sz=(b-a)>>20; name=p[5] if len(p)>5 else ''
                if name=='[heap]': cur='heap'
                elif name=='': cur='anon_small' if sz<=64 else 'anon_big'
                elif 'nvidia' in name or 'cuda' in name.lower(): cur='nvidia'
                elif name.startswith('/'): cur='file'
                else: cur='other'
            elif p[0]=='Rss:': c[cur]=c.get(cur,0)+int(p[1])
            elif p[0]=='Swap:': c[cur+'_swap']=c.get(cur+'_swap',0)+int(p[1])
        st=dict(l.split(':',1) for l in open(f'/proc/{pid}/status'))
        out.write(f"{time.time():.0f} rss={st['VmRSS'].split()[0]} swap={st['VmSwap'].split()[0]} "+' '.join(f'{k}={v//1024}M' for k,v in sorted(c.items()))+'\n'); out.flush()
    except Exception as e: pass
    time.sleep(iv)
