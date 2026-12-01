"""Instrument upstream GLiREL. Hooks observe the unmodified inference computation."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, PreTrainedModel
from glirel import GLiREL

MODEL_ID = 'jackboyla/glirel-large-v0'
MODEL_REVISION = '40a523e12a8432d6da364cf2a195a28755ff04d3'
SCHEMA = 3
LOCK = threading.RLock()
_MODEL = None

SCENARIOS = [
    {'id': 'company', 'name': 'Người sáng lập & trụ sở',
     'text': 'Steve Jobs co-founded Apple. Apple is headquartered in Cupertino.',
     'entities': 'Steve Jobs; Apple; Cupertino',
     'labels': 'co-founder; headquartered in; acquired by; spouse'},
    {'id': 'science', 'name': 'Khoa học & gia đình',
     'text': 'Marie Curie was born in Warsaw. She married Pierre Curie.',
     'entities': 'Marie Curie; Warsaw; Pierre Curie',
     'labels': 'place of birth; spouse; employer; educated at'},
    {'id': 'acquisition', 'name': 'Đổi hướng thương vụ',
     'text': 'Microsoft acquired GitHub in 2018. GitHub is based in San Francisco.',
     'entities': 'Microsoft; GitHub; San Francisco',
     'labels': 'acquired by; headquartered in; subsidiary of; founder'},
]

def tokenize(text):
    return list(re.finditer(r'\w+(?:[-_]\w+)*|\S', text))

def prepare(text, entities, labels):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Nhập một câu để chạy inference.')
    if len(text) > 1800:
        raise ValueError('Giới hạn demo: 1800 ký tự.')
    matches = tokenize(text)
    tokens = [m.group() for m in matches]
    if len(tokens) > 120:
        raise ValueError('Giới hạn demo: 120 token; không cắt input âm thầm.')
    names = [s.strip() for s in entities.split(';') if s.strip()]
    labs = [s.strip() for s in labels.split(';') if s.strip()]
    if not 1 <= len(labs) <= 8 or len(set(labs)) != len(labs):
        raise ValueError('Cần 1–8 nhãn khác nhau, ngăn cách bằng dấu ;')
    if any(len(s) > 64 for s in labs):
        raise ValueError('Mỗi nhãn tối đa 64 ký tự.')
    spans = []
    for name in names:
        nt = [m.group() for m in tokenize(name)]
        found = [i for i in range(len(tokens) - len(nt) + 1) if tokens[i:i+len(nt)] == nt]
        if not found:
            raise ValueError(f'Không tìm thấy thực thể “{name}” trong câu (phân biệt hoa thường).')
        # Each occurrence is an entity mention; no coreference merging.
        for i in found:
            if not any(s['start'] == i and s['end'] == i+len(nt)-1 for s in spans):
                spans.append({'text': name, 'start': i, 'end': i+len(nt)-1,
                              'char_start': matches[i].start(), 'char_end': matches[i+len(nt)-1].end()})
    spans.sort(key=lambda s: (s['start'], s['end']))
    if not 2 <= len(spans) <= 8:
        raise ValueError('Chọn 2–8 mention thực thể (mỗi lần xuất hiện được tính riêng).')
    if any(b['start'] <= a['end'] for a,b in zip(spans, spans[1:])):
        raise ValueError('Demo cần các span thực thể không chồng nhau.')
    if any(t in {'[REL]', '[SEP]', '[E]', '[/E]'} for t in labs):
        raise ValueError('Nhãn không được trùng special token.')
    return tokens, spans, labs

def load_model():
    global _MODEL
    with LOCK:
        if _MODEL is not None:
            return _MODEL
        path = ROOT / 'models/glirel/pytorch_model.bin'
        if not path.exists() or path.stat().st_size != 1866504702:
            raise RuntimeError('Checkpoint chưa đầy đủ. Chạy python download_assets.py. Không có điểm model giả thay thế.')
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        cfg = json.loads((ROOT/'models/glirel/glirel_config.json').read_text())
        cfg['model_name'] = str(ROOT/'models/encoder')
        cfg['device'] = 'cpu'
        # The GLiREL state_dict contains the complete fine-tuned encoder.
        # Build its architecture locally, then STRICTLY load every parameter.
        # This avoids downloading the redundant base encoder weights.
        encoder_cfg = AutoConfig.from_pretrained(cfg['model_name'], local_files_only=True)
        # Construct on meta to avoid temporarily allocating a second ~1.87 GB
        # random model before the complete checkpoint replaces every parameter.
        original_resize = PreTrainedModel.resize_token_embeddings
        def resize_without_random_statistics(module, *args, **kwargs):
            kwargs['mean_resizing'] = False
            return original_resize(module, *args, **kwargs)
        with torch.device('meta'), patch(
            'glirel.modules.transformer_embeddings.AutoModel.from_pretrained',
            side_effect=lambda *a, **k: AutoModel.from_config(encoder_cfg)
        ), patch.object(PreTrainedModel,'resize_token_embeddings',resize_without_random_statistics):
            model = GLiREL(argparse.Namespace(**cfg))
        weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        result = model.load_state_dict(weights, strict=True, assign=True)
        assert not result.missing_keys and not result.unexpected_keys
        # Nonpersistent positional IDs are not checkpoint parameters.
        for module in model.modules():
            for name, buffer in list(module._buffers.items()):
                if buffer is not None and buffer.is_meta:
                    if name != 'position_ids':
                        raise RuntimeError(f'Uninitialized nonpersistent buffer: {name}')
                    module._buffers[name] = torch.arange(buffer.shape[-1],dtype=buffer.dtype).expand(buffer.shape).clone()
        model.to('cpu').eval()
        _MODEL = model
        return model

def key_for(text, entities, labels):
    canonical = json.dumps([SCHEMA, MODEL_REVISION, text, entities, labels], ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:20]

def decode(scores, pairs, entities, labels, threshold=0.5, top_k=1):
    rows = []
    for p, (u,v) in enumerate(pairs):
        indices = sorted(range(len(labels)), key=lambda c: -scores[p][c])
        above = [c for c in indices if scores[p][c] > threshold]
        if top_k > 0:
            above = above[:top_k]
        for c in above:
            rows.append({'pair': p, 'head': u, 'tail': v, 'label_index': c,
                         'label': labels[c], 'score': scores[p][c]})
    return sorted(rows, key=lambda r: -r['score'])

def infer(text, entities, labels, use_cache=True):
    tokens, spans, labs = prepare(text, entities, labels)
    key = key_for(text, entities, labels)
    folder = ROOT/'checkpoints/runs'/key
    if use_cache and (folder/'trace.json').exists() and (folder/'tensors.npz').exists():
        payload = json.loads((folder/'trace.json').read_text(encoding='utf-8'))
        payload['cache_hit'] = True
        return payload
    with LOCK, torch.inference_mode():
        model = load_model()
        prompt_check = [item for label in labs for item in ['[REL]', label]] + ['[SEP]']
        encoded_check = model.token_rep_layer.bert_layer.tokenizer(
            [prompt_check + tokens], is_split_into_words=True, truncation=False)
        if len(encoded_check['input_ids'][0]) > 512:
            raise ValueError('Prompt + câu vượt 512 subtoken; hãy giảm số nhãn hoặc độ dài câu.')
        tensors = {}
        hooks = []
        def save(name, value):
            if isinstance(value, torch.Tensor):
                tensors[name] = value.detach().cpu().numpy().copy()
        def capture(name):
            def hook(module, args, output):
                save(name, output['embeddings'] if isinstance(output,dict) else output)
            return hook
        def observer(module, args, kwargs, output):
            save('input_ids', args[0] if args else kwargs['input_ids'])
            save('attention_mask', kwargs['attention_mask'])
            save('encoder_last_hidden', output.last_hidden_state)
            for i, state in enumerate(output.hidden_states):
                save(f'encoder_layer_{i}', state)
        def with_hidden(module, args, kwargs):
            kwargs['output_hidden_states'] = True
            return args, kwargs
        bert = model.token_rep_layer.bert_layer.model
        hooks.append(bert.register_forward_pre_hook(with_hidden, with_kwargs=True))
        hooks.append(bert.register_forward_hook(observer, with_kwargs=True))
        modules = {
            'pooled_projected': model.token_rep_layer,
            'lstm': model.rnn,
            'start_projected': model.span_rep_layer.rel_rep_layer.span_marker.project_start,
            'end_projected': model.span_rep_layer.rel_rep_layer.span_marker.project_end,
            'entities': model.span_rep_layer.rel_rep_layer.span_marker,
            'pairs': model.span_rep_layer,
            'labels': model.prompt_rep_layer,
            'label_linear_1': model.prompt_rep_layer[0],
            'label_relu': model.prompt_rep_layer[2],
            'logits': model.scorer,
        }
        for name,module in modules.items():
            hooks.append(module.register_forward_hook(capture(name)))
        ner = [[s['start'],s['end'],'ENTITY',s['text']] for s in spans]
        started = time.perf_counter()
        try:
            batch = model.collate_fn([{'tokenized_text':tokens,'ner':ner}], relation_types=labs,device='cpu')
            logits, _, _, _ = model.compute_score(batch)
        finally:
            for hook in hooks:
                hook.remove()
        elapsed = (time.perf_counter()-started)*1000
        prompt = [item for label in labs for item in ['[REL]',label]]+['[SEP]']
        elements = prompt+tokens
        tokenizer = model.token_rep_layer.bert_layer.tokenizer
        encoding = tokenizer([elements],is_split_into_words=True,return_tensors='pt',padding=True,truncation=False)
        ids = encoding['input_ids'][0].tolist()
        if len(ids) > 512:
            raise ValueError('Prompt + câu vượt 512 subtoken; hãy giảm số nhãn hoặc độ dài câu.')
        word_ids = encoding.word_ids(0)
        pooled = tensors['pooled_projected'][0]
        tensors['label_mean'] = pooled[:2*len(labs)].reshape(len(labs),2,-1).mean(axis=1)
        pair_indices = [(u,v) for u in range(len(spans)) for v in range(len(spans)) if u != v]
        tensors['pair_concat'] = np.array([np.concatenate([tensors['entities'][0,u],tensors['entities'][0,v]]) for u,v in pair_indices])
        tensors['endpoint_concat_relu'] = np.array([np.maximum(0,np.concatenate([
            tensors['start_projected'][0,s['start']],tensors['end_projected'][0,s['end']]])) for s in spans])
        tensors['scores'] = torch.sigmoid(logits)[0].cpu().numpy()
        # Entire real FFN matrices, not decorative or sampled weights.
        for name,module in [('label_ffn_1', model.prompt_rep_layer[0]),('label_ffn_2', model.prompt_rep_layer[3])]:
            save(name+'_weight',module.weight)
            save(name+'_bias',module.bias)
        # Match the stock public decoder independently (all labels, threshold 0).
        reference = model.predict(batch, threshold=0.0)[0]
        reference_scores = { (tuple(r[0][0]),tuple(r[0][1]),r[1]):r[2] for r in reference }
        max_error = 0.0
        for p,(u,v) in enumerate(pair_indices):
            for c,label in enumerate(labs):
                expected = reference_scores[(tuple(ner[u][:2]),tuple(ner[v][:2]),label)]
                max_error = max(max_error, abs(expected-float(tensors['scores'][p,c])))
        assert max_error < 1e-6, max_error
        scores = tensors['scores'].tolist()
        meta = {
            'schema':SCHEMA, 'run_id':key, 'mode':'checkpoint', 'cache_hit':False,
            'text':text,'entity_input':entities,'label_input':labels,'tokens':tokens,
            'entities':spans,'labels':labs,'pairs':pair_indices,'elements':elements,
            'prompt_length':len(prompt),'subtokens':tokenizer.convert_ids_to_tokens(ids),
            'input_ids':ids,'word_ids':word_ids,'scores':scores,'logits':tensors['logits'][0].tolist(),
            'model':MODEL_ID,'revision':MODEL_REVISION,'elapsed_ms':round(elapsed,1),
            'encoder_layers':len([x for x in tensors if x.startswith('encoder_layer_')])-1,
            'dimension':int(tensors['pairs'].shape[-1]),'encoder_dimension':int(tensors['encoder_last_hidden'].shape[-1]),
            'refine_prompt':bool(model.config.refine_prompt),'refine_relation':bool(model.config.refine_relation),
            'public_decoder_max_error':max_error,
            'tensor_shapes':{name:list(a.shape) for name,a in tensors.items()},
            'default_relations':decode(scores,pair_indices,spans,labs),
        }
        # Small browser payload, full tensors are retained losslessly on disk.
        keys = ['pooled_projected','lstm','start_projected','end_projected','entities','pairs','labels','label_linear_1','label_relu']
        meta['vectors'] = {name:tensors[name][0,:,:24].tolist() for name in keys}
        meta['vectors']['label_mean'] = tensors['label_mean'][:,:24].tolist()
        meta['layer_slices'] = [tensors[f'encoder_layer_{i}'][0,:,:24].tolist() for i in range(meta['encoder_layers']+1)]
        # Exact dot products by component: show arbitrary 24-dimensional windows.
        meta['pair_vectors'] = tensors['pairs'][0].tolist()
        meta['label_vectors'] = tensors['labels'][0].tolist()
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'tensors.npz',**tensors)
        (folder/'trace.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
        return meta

def neuron(run_id, label, output):
    if not re.fullmatch(r'[0-9a-f]{20}',run_id):
        raise ValueError('Run ID không hợp lệ.')
    with np.load(ROOT/'checkpoints/runs'/run_id/'tensors.npz') as t:
        if not 0 <= label < t['label_relu'].shape[1] or not 0 <= output < t['labels'].shape[2]:
            raise ValueError('Chỉ số neuron không hợp lệ.')
        activation = t['label_relu'][0,label]
        weight = t['label_ffn_2_weight'][output]
        products = activation*weight
        return {'activation':activation.tolist(),'weight':weight.tolist(),'products':products.tolist(),
                'bias':float(t['label_ffn_2_bias'][output]),'sum':float(products.sum()),
                'output':float(t['labels'][0,label,output]),'dimension':output}
