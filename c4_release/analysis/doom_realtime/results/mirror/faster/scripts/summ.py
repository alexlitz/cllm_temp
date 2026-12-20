import json,glob,sys,statistics
O=sys.argv[1]
for c in sys.argv[2:]:
    v=[]
    for f in sorted(glob.glob(f'{O}/{c}_r*.json')):
        try: d=json.load(open(f))
        except Exception as e: v.append(('ERR',f)); continue
        m=d.get('mirror') or {}
        g=d.get('gpu') or []
        v.append(dict(fps=d.get('verifiedFpsAfterFirst'),eq=f"{d.get('framesEqualCommitted')}/{d.get('framesWithCommitted')}",rej=d.get('rejected'),wall=d.get('wallS'),
          fast=m.get('fastBusyS'),fastrr=m.get('fastRunRoundS'),orch=d.get('orchBusyS'),cpuv=d.get('cpuVerifyBusyS'),cpuR=d.get('cpuRounds'),
          gk=[x.get('gpuKernelS') for x in g],gst=[x.get('gpuSteps') for x in g],stage=[x.get('stageS') for x in g],hostchk=[x.get('hostCheckS') for x in g],acc=d.get('acceptedSteps'),drafted=d.get('drafted')))
    fp=[x['fps'] for x in v if isinstance(x,dict) and x['fps']]
    print(c,'median',round(statistics.median(fp),2) if fp else None,'min',min(fp) if fp else None,'max',max(fp) if fp else None)
    for x in v: print('   ',x)
