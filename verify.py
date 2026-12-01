"""Independent mathematical checks against saved tensors + upstream decoder."""
import json
from pathlib import Path
import numpy as np
import torch
from engine import ROOT, SCENARIOS, infer, prepare, decode, load_model

def check():
    results=[]
    for s in SCENARIOS:
        d=infer(s['text'],s['entities'],s['labels'])
        with np.load(ROOT/'checkpoints/runs'/d['run_id']/'tensors.npz') as t:
            pairs=t['pairs'][0];labels=t['labels'][0]
            dots=pairs.astype('float64')@labels.astype('float64').T
            error=float(np.max(np.abs(dots-t['logits'][0])))
            assert error<2e-5,error
            sigmoid=1/(1+np.exp(-t['logits'][0].astype('float64')))
            assert np.allclose(sigmoid,t['scores'],atol=1e-7)
            hidden=np.maximum(0,t['label_mean']@t['label_ffn_1_weight'].T+t['label_ffn_1_bias'])
            assert np.allclose(hidden,t['label_relu'][0],atol=2e-5)
            reconstructed=hidden@t['label_ffn_2_weight'].T+t['label_ffn_2_bias']
            ffn_error=float(np.max(np.abs(reconstructed-labels)))
            assert ffn_error<2e-5,ffn_error
            for p,(u,v) in enumerate(d['pairs']):
                assert u!=v
                assert np.array_equal(t['pair_concat'][p],np.concatenate([t['entities'][0,u],t['entities'][0,v]]))
            assert len(d['pairs'])==len(d['entities'])*(len(d['entities'])-1)
            assert len(d['layer_slices'])==25
            assert np.array_equal(t['input_ids'][0],d['input_ids'])
            assert np.array_equal(t['scores'],np.array(d['scores'],dtype='float32'))
            for name,arr in t.items():
                assert np.isfinite(arr).all(),name
        model=load_model()
        ner=[[e['start'],e['end'],'ENTITY',e['text']] for e in d['entities']]
        for threshold,top_k in [(.1,1),(.5,2),(.9,-1)]:
            with torch.inference_mode():
                upstream=model.predict_relations(d['tokens'],d['labels'],ner=ner,threshold=threshold,top_k=top_k)
            actual=decode(d['scores'],d['pairs'],d['entities'],d['labels'],threshold,top_k)
            a={(tuple(ner[r['head']][:2]),tuple(ner[r['tail']][:2]),r['label']):r['score'] for r in actual}
            # Public API converts inclusive span ends to exclusive positions.
            b={(tuple([r['head_pos'][0],r['head_pos'][1]-1]),tuple([r['tail_pos'][0],r['tail_pos'][1]-1]),r['label']):r['score'] for r in upstream}
            assert a.keys()==b.keys(),(a,b)
            assert all(abs(a[k]-b[k])<1e-6 for k in a)
        item={'scenario':s['id'],'run_id':d['run_id'],'pairs':len(d['pairs']),
              'elapsed_ms':d['elapsed_ms'],'dot_error':error,'ffn_error':ffn_error,
              'public_decoder_error':d['public_decoder_max_error'],'default_relations':d['default_relations']}
        results.append(item)
        print(json.dumps(item,ensure_ascii=False),flush=True)
    for bad in [('hello','missing; entity','spouse'),('Apple is here.','Apple','founder'),('A B','A; B','x; x')]:
        try:prepare(*bad)
        except ValueError:pass
        else:raise AssertionError('Invalid input accepted')
    p=ROOT/'validation';p.mkdir(exist_ok=True)
    (p/'numerical.json').write_text(json.dumps({'passed':True,'scenarios':results},ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: tensors, sigmoid, FFN, directed pairs, public decoder, input validation.')
if __name__=='__main__':check()
