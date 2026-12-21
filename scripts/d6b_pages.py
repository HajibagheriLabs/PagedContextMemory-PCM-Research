"""Fingerprint actual reader-specific pages before scoring, using only frozen sources."""
import sys,os,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from d6b_inputs import *
from pcm.chunking import cut_document
from pcm.index.code_units import cut_code
from filelock import FileLock


def fingerprint(u):
    h=hashlib.sha256()
    for name in ('ids','bounds','page_of','unit_file','unit_lines'):
        if hasattr(u,name):
            a=getattr(u,name)
            h.update(name.encode()+str(a.shape).encode()+a.tobytes())
    h.update(b'four 128-token units per nominal page')
    return h.hexdigest()


@lru_cache(None)
def gettok(key):return tokenizer(C['readers'][key])


def measure_page(x):
    p=CACHE/(digest(x['id'])+'.json')
    check(sha(p)==x['file'],'cache')
    ex=json.loads(p.read_bytes())
    s=ex['context']
    check(digest(s)==x['source'],'source')
    iscode=x['task'].startswith('code')
    fields={}
    for key in KEYS:
        u=(cut_code if iscode else cut_document)(gettok(key),s,128,32)
        check(u.n_tokens==x['readers'][key]['tokens'],'tokens')
        fields[key]=fingerprint(u)
    return dict(id=x['source'],pages=fields,bytes=len(s.encode()),version=sha(Path(__file__)))


def main():
    from concurrent.futures import ProcessPoolExecutor
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['OMP_NUM_THREADS']='1'
    log=JsonlLog(CACHE/'pages.log')
    saved={x['id']:x for x in log.rows()}
    check(not log.bad_lines and all(x['version']==sha(Path(__file__)) for x in saved.values()),'page journal')
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=2) as pool:
        while True:
            final=(OUT/'manifest.json').exists()
            if final:rows=json.loads((OUT/'manifest.json').read_bytes())['rows']
            else:rows=[x for path in sorted(CACHE.glob('*.jsonl')) for r in JsonlLog(path).rows() if not r['reason'] for x in r['data']]
            todo={x['source']:x for x in rows if x['source'] not in saved}
            for r in pool.map(measure_page,todo.values(),chunksize=3):
                log.append(r)
                saved[r['id']]=r
                if len(saved)%25==0:print('page maps',len(saved),round(time.monotonic()-start,1),flush=True)
            if final:break
            if not todo:
                print('caught up with candidate builder. Run again after manifest publication.')
                return
    panel={}
    for x in rows:
        ex=json.loads((CACHE/(digest(x['id'])+'.json')).read_bytes())
        panel[x['id']]=dict(source=x['source'],pages=saved[x['source']]['pages'],bytes=saved[x['source']]['bytes'],
            question=ex['question'],answers=ex['answers'],params=ex.get('params'),prior_exposure=x['task'].startswith('babilong'),
            evidence=[[e['char_start'],e['char_end']] for e in ex['evidence']])
    path=OUT/'pages.json'
    if path.exists():check(json.loads(path.read_bytes())==panel,'page drift')
    else:atomic_write_json(path,panel)
    print('pages',len(panel),sha(path))


if __name__=='__main__':
    with FileLock(str(ROOT/'logs/e29-pages.lock'),timeout=0):main()
