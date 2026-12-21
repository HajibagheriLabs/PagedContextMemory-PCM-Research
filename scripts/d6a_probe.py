"""Readiness tests on fixtures disjoint from every scored panel."""
from pcm.readers.readiness import C, HOME, check, render, answer, layout, digest
from pcm.runlog import atomic_write_json


def fixture(tok, r, cap):
    prefix = 'Reference word at the beginning: amber.\n'
    suffix = '\nWhat was the reference word? Answer with the word only.'
    target = cap-C['fixture_reserve']
    n = target//2
    for _ in range(12):
        source = prefix+' sky'*n+suffix
        s,ids = render(tok,r,source)
        if len(ids)==target:
            check(source in s and source in tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False), 'evidence serialization')
            return s,ids
        n += target-len(ids)
    raise ValueError('capacity fixture length')


def probe(key,r,s,tok,save,prior):
    meta = layout(s,r)
    meta.update(template=tok.chat_template,template_hash=digest(tok.chat_template),vocabulary=len(tok),
                specials=tok.special_tokens_map,ids=tok.all_special_ids)
    atomic_write_json(HOME/(key+'-layout.json'),meta)
    for text in ['café — 東京 Ελληνικά 🌐', 'def lookup(x):\n    return x + 17\n', 'e\u0301 α\tβ  \nEND']:
        if r['arch']=='qwen3':
            import unicodedata
            normalized=unicodedata.normalize('NFC',text)
            check(tok.encode(text,add_special_tokens=False)==tok.encode(normalized,add_special_tokens=False),'unexpected normalization')
            text=normalized
        raw = tok.encode(text,add_special_tokens=False)
        check(tok.decode(raw,clean_up_tokenization_spaces=False)==text,'Unicode round trip '+ascii(text))
        formatted,ids = render(tok,r,text)
        check(s.tokenize(formatted)==ids,'serving tokenizer mismatch '+ascii(text))
    msg='Reply with only the number 17. Do not explain.'
    _,ids = render(tok,r,msg)
    n=C['fixture_reserve']
    cold = [answer(s,tok,r,ids,n) for _ in range(2)]
    check(cold[0]['output_hash']==cold[1]['output_hash'],'greedy repeat')
    check(cold[0]['prediction'].strip()=='17' and cold[0]['stop']=='eos','answer extraction or stop '+repr(cold[0]))
    _,other=render(tok,r,msg.replace('17','23'))
    expected=answer(s,tok,r,other,n)
    warm=[answer(s,tok,r,x,n,True) for x in [ids,other,other]]
    cache=all(x['output_hash']==y['output_hash'] and x['timings']['prompt_n']<len(z)
              for x,y,z in zip(warm,[cold[0],expected,expected],[ids,other,other]))
    save(dict(id=key+'/fixtures',reader=key,status='ok',cold=cold+[expected],warm=warm,cache_equivalent=cache,
              cache_enabled=False))
    for cap in C['capacity']:
        uid=key+'/capacity/'+str(cap)
        if cap>r['native'] or uid in prior:
            continue
        formatted,ids=fixture(tok,r,cap)
        check(s.tokenize(formatted)==ids,'capacity token mismatch')
        request=n-1 if cap==r['native'] and r['arch']!='gemma3' else n
        row=answer(s,tok,r,ids,request)
        row['requested']=request
        save(dict(row,id=uid,reader=key,status='ok',capacity=cap,reserve=n,evidence_serialized=True,
                  recalled='amber' in row['prediction'].lower()))
