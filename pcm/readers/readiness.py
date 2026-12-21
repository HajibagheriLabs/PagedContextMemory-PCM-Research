"""E28 text-only reader. No changes to historical reader identities."""
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import psutil
import yaml
from pcm.readers.server import LlamaServer, identity_args, llama_server_version

ROOT = Path(__file__).resolve().parents[2]
C = yaml.safe_load((ROOT/'configs/d6a_readiness.yaml').read_text(encoding='utf8'))
HOME = ROOT/'results'/C['experiment']
EXE = ROOT/C['server']


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(s):
    return hashlib.sha256(s.encode('utf8')).hexdigest()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def locations(r):
    root = Path(C['root'])
    return root/'gguf'/r['file'], root/'tokenizers'/r['tokenizer']


def inventory(r, old=None):
    sys.path.insert(0,str(ROOT/'third_party/llama.cpp/b11681-src/llama.cpp-b11681/gguf-py'))
    from gguf import GGUFReader
    gg, folder = locations(r)
    sig = [gg.stat().st_size, gg.stat().st_mtime_ns]
    h = old['weight_hash'] if old and old['stat']==sig else sha(gg)
    check(h == r['sha256'], 'wrong GGUF')
    reader = GGUFReader(str(gg))
    a = r['arch']
    keys = ['general.name','general.architecture','general.file_type','tokenizer.ggml.bos_token_id',
            'tokenizer.ggml.eos_token_id']+[a+'.'+k for k in ['block_count','context_length','attention.key_length',
            'attention.head_count_kv','attention.sliding_window']]
    meta = {k:reader.fields[k].contents() for k in keys if k in reader.fields}
    types = dict(collections.Counter(t.tensor_type.name for t in reader.tensors))
    check(meta['general.file_type']==18 and 'Q6_K' in types and meta['general.architecture']==a, 'wrong variant')
    check([meta[a+'.'+k] for k in ('block_count','attention.head_count_kv','attention.key_length')]==r['geometry'], 'geometry')
    check(meta[a+'.context_length']>=r['native'], 'native limit')
    if r.get('sliding'):
        check(meta[a+'.attention.sliding_window']==r['sliding'], 'local span')
    files = {p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.suffix in ('.json','.jinja','.model')}
    def load(p):
        return json.loads(p.read_text(encoding='utf8'))
    check(load(folder/'generation_config.json')['eos_token_id']==r['stops'], 'stop ids')
    if a in ('glm4','gemma3'):
        trees = folder/'.cache/huggingface/trees'
        for rev in {r['revision'],r.get('tokenizer_revision',r['revision'])}:
            tree = load(trees/(rev+'.json'))['files']
            for n,hx in files.items():
                blob = (folder/n).read_bytes()
                if 'lfs_sha256' in tree[n]:
                    blob = f'version https://git-lfs.github.com/spec/v1\noid sha256:{hx}\nsize {len(blob)}\n'.encode()
                gitid = hashlib.sha1(b'blob '+str(len(blob)).encode()+bytes(1)+blob).hexdigest()
                check(gitid==tree[n]['blob_id'], 'artifact mismatch '+n)
    v = str(llama_server_version(EXE))
    check('11681' in v and '5e03a1ff4' in v, 'server build '+v)
    return dict(reader=r,weight_hash=h,stat=sig,files=files,metadata=meta,tensor_types=types,
                server=v,exe_sha256=sha(EXE),args=C['args'],template_gguf=digest(str(reader.fields['tokenizer.chat_template'].contents())) if 'tokenizer.chat_template' in reader.fields else None)


def tokenizer(r):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(locations(r)[1], local_files_only=True, trust_remote_code=False)


def render(tok, r, text):
    s = tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,
                                add_generation_prompt=True,enable_thinking=False)
    ids = tok.encode(s,add_special_tokens=False)
    check([i for i in ids if i in r['controls']]==r['controls'], 'control sequence')
    return s, ids


def server(r):
    return LlamaServer(EXE,locations(r)[0],r['native'],args=C['args'],name='e28-'+r['arch'])


def layout(s,r):
    log = s.log_file.read_text(encoding='utf8',errors='replace')
    lines = [line for line in log.splitlines() if re.search('offloaded |KV buffer|KV self|KV cache|KV size|K [(]|n_ctx |n_swa |n_layer |n_ctx_seq|SWA|flash_attn|n_ctx_train|n_gpu_layers',line,re.I)]
    n = r['geometry'][0]+1
    check(f'offloaded {n}/{n} layers to GPU' in log,'offload')
    check(re.search(r'n_ctx_seq\s*=\s*'+str(r['native']),log),'served capacity')
    kv = [l for l in lines if 'K (' in l and 'V (' in l]
    check(kv and all('K (q8_0)' in l and 'V (q8_0)' in l for l in kv),'KV layout')
    if r.get('sliding'):
        check(len(kv)==2 and any('40 layers' in l for l in kv) and any('8 layers' in l for l in kv), 'hybrid KV')
    return dict(log=lines,argv=identity_args(s.cmd),load_memory=s.vram.report())


def answer(s,tok,r,ids,n,cache=False):
    check(len(ids)+n<=r['native'],'overflow')
    s.vram.reset()
    start = time.perf_counter()
    x = s.post('/completion',dict(prompt=ids,temperature=0,top_k=1,seed=0,cache_prompt=cache,
                              return_tokens=True,n_predict=n,stream=False,n_probs=0))
    dt = time.perf_counter()-start
    timings = x['timings']
    check(not x.get('truncated') and x['tokens_evaluated']==len(ids),'truncated input')
    check(cache or timings['prompt_n']==len(ids),'unexpected prefix reuse')
    gen = x['tokens']
    stop = next((i for i,v in enumerate(gen) if v in r['stops']),len(gen))
    text = tok.decode(gen[:stop],skip_special_tokens=True).strip()
    return dict(prediction=text,stop=x.get('stop_type'),prompt=len(ids),new=len(gen),
                output_hash=digest(str(gen)),prompt_hash=digest(str(ids)),seconds=dt,timings=timings,
                memory=s.vram.report(),host_used=psutil.virtual_memory().used)
