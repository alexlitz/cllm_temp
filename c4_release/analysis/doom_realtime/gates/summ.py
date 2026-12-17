import json,glob,sys
for f in sorted(glob.glob(f'/tmp/mirror_k/{sys.argv[1]}/*.json')):
    try: d=json.load(open(f))
    except Exception: print('bad',f); continue
    k=d['keys']; L=k['latencyImmediate']; P=k['framePeriodImmediate']; pc=[x for x in k['paced35Hz'] if x['jitterBufferFrames']==1][0]
    print(f.split('/')[-1][:-5], 'frames',k['frames'], d['rejected'], d.get('gpuError'), 'fps %.1f'%k['verifiedFpsAfterFirst'], 'lat p50/p95/max', L['p50Ms'],L['p95Ms'],L['maxMs'],'n',L['n'], '| period p50/p95/max', P['p50Ms'],P['p95Ms'],P['maxMs'], '| paced(buf1) lat p50/p95', pc['latency']['p50Ms'], pc['latency']['p95Ms'], 'late',pc['lateFrames'], '| lead p50', k['commitLeadFrames']['p50'], 'stall', k['draftInputStallS'])
