"""Read display-only progress without parsing the scientific checkpoint."""
import json
import math

from . import g1_checkpoint


def read(native):
    try:
        document=json.loads((native/'progress.json').read_bytes())
        if document['schema']!='frreact.g1-progress/1':
            return None
        first,end=document['first_s'],document['end_s']
        updates=document['updates']
        if not (math.isfinite(first) and math.isfinite(end) and 0<=first<=end
                and type(updates) is int and 0<=updates<=len(document['stages'])):
            return None
        stage=document['recovery_stage']
        clock=document['last_clock']
        if (updates and (not stage or end<=first or clock['end_s']!=end)) or (not updates and stage is not None):
            return None
        return document
    except (OSError, ValueError, TypeError, KeyError):
        return None


def supply(results, plan, summary=None):
    child=plan.get('active_child')
    if child:
        summary=summary if summary is not None else read(results/child/'fields/g1_native')
        if summary:
            if stage:=summary['recovery_stage']:
                return dict(progress_s=plan['accepted_s']+summary['end_s']-summary['first_s'],
                            recovery_run=child,recovery_stage=stage)
            return dict(progress_s=plan['accepted_s'],recovery_run=plan.get('last_checkpoint'),recovery_stage=None)
    return g1_checkpoint.progress(results,plan)
