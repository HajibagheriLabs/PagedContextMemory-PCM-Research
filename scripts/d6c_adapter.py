"""E30 exact repeats and cold native comparisons. Retain the validated transport."""
from d6b_adapter import selector, prepare, completion, ShortWarmStream, psutil, torch
from d6c_inputs import digest, check
from pcm.eval import metrics
import time


def measure(s,tok,r,x,row,key,arm,obj,reuse):
    check(reuse,'exact repeat not validated')
    torch.cuda.synchronize()
    s.vram.reset()
    start=time.perf_counter()
    ids,meta,idx=prepare(x,row,key,arm,tok,obj)
    torch.cuda.synchronize()
    room=len(ids)+row['reserve']
    check(room<=r['native'],'overflow')
    if arm=='native':check(room==row['readers'][key]['formatted_reserve'],'native drift')
    y=completion(s,tok,r,ids,row['reserve'])
    torch.cuda.synchronize()
    cold=time.perf_counter()-start
    peak=s.vram.report()['peak_device_used_gib']
    host=psutil.virtual_memory().used
    s.vram.reset()
    ws=time.perf_counter()
    second,_,_=prepare(x,row,key,arm,tok,obj,idx)
    torch.cuda.synchronize()
    check(second==ids,'repeat prompt mismatch')
    try:
        w=completion(s,tok,r,second,row['reserve'],True)
    except ShortWarmStream as exc:
        w=exc.args[0]
    else:
        w['matched']=w['output_hash']==y['output_hash']
        w['valid']=w['matched'] and w['cache_hit']>0
        w['reason']='ok' if w['valid'] else ('cache_miss' if not w['cache_hit'] else 'answer_changed')
    torch.cuda.synchronize()
    w.update(wall=time.perf_counter()-ws,peak=s.vram.report()['peak_device_used_gib'],host=psutil.virtual_memory().used)
    y.update(meta,wall=time.perf_counter()-start,cold_s=cold,peak=peak,host=host,warm=w,warm_s=w['wall'],
             score=metrics.score(y['prediction'],x),prompt_hash=digest(str(ids)),formatted_reserve=room)
    return y
