"""Aggregate source-identical split gate reports without relabeling deferrals."""
import argparse,hashlib,json
from pathlib import Path


def collect(paths):
    reports=[json.loads(path.read_text()) for path in paths]
    first=reports[0];expected=set(first['selected_cases']);results={}
    invariant=('project_dependencies','parameters','model_class','parameter_dtype','tf32',
               'tied_embeddings','config','channels','ffn_units','composition',
               'phase_compensation','parking_phase','frame_tokens','extension_tokens',
               'custom_mask','host_arithmetic_overlay')
    for report in reports:
        for key in invariant:assert report[key]==first[key],key
        assert set(report['results'])<=expected
        assert not set(results)&set(report['results']),'Duplicate measured case'
        results.update(report['results'])
    assert set(results)==expected,sorted(expected-set(results))
    assert len(expected)==169
    merged={key:first[key] for key in invariant}
    merged.update(scope='Union of source-identical measured cases; original deferrals preserved in inputs',
        complete=True,selected_cases=first['selected_cases'],results=results,
        passed=sum(r['ok'] for r in results.values()),measured=len(results),
        all_cases_exact=all(r['ok'] for r in results.values()),
        physical_forward_calls=sum(r['physical_forward_calls'] for r in reports),
        emitted_sequence_tokens=sum(r['emitted_tokens'] for r in results.values()),
        frames=sum(r['frames'] for r in results.values()),
        wall_seconds=sum(r['wall_seconds'] for r in reports),
        peak_rss_mib=max(r['peak_rss_mib'] for r in reports),
        peak_gpu_allocated_mib=max(r.get('peak_gpu_allocated_mib',0) for r in reports),
        first_failure=next(({'case':name,**r.get('first_bad',{})} for name,r in results.items() if not r['ok']),None),
        reports=[dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      measured=r['measured'],deferred_cases=r.get('deferred_cases',[])) for path,r in zip(paths,reports)],
        collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return merged

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reports',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();result=collect(args.reports)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:result[k] for k in ('passed','measured','frames','physical_forward_calls','emitted_sequence_tokens','first_failure')})
    raise SystemExit(not result['all_cases_exact'])
