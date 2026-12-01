"""Entrypoint for GitHub -> Streamlit Community Cloud. No separate API server."""
import json
import re
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='GLiREL Inference Lab',layout='wide',initial_sidebar_state='collapsed')
st.markdown('''<style>html,body,[data-testid="stAppViewContainer"],.stApp{background:#09090B} [data-testid="stHeader"],#MainMenu,footer{display:none} [data-testid="stMainBlockContainer"],.block-container{padding:0!important;max-width:100%!important} [data-testid="stVerticalBlock"]{gap:0} iframe{display:block;border:0} [data-testid="stAppViewContainer"],[data-testid="stMain"]{overflow:hidden!important;height:100vh}.st-key-trace_download{position:fixed!important;bottom:38px;right:24px;width:88px!important;z-index:1000}.st-key-trace_download button{height:34px!important;min-height:34px!important;padding:0 10px!important;font-size:14px!important;background:#18181B;border:1px solid #27272A;border-radius:4px;white-space:nowrap}</style>''',unsafe_allow_html=True)

@st.cache_resource
def backend():
    import engine
    return engine

engine=backend()
if not (ROOT/'streamlit_component/index.html').exists():
    from prepare_streamlit_component import build
    build()
canvas=components.declare_component('glirel_canvas',path=str(ROOT/'streamlit_component'))

if 'initial_trace' not in st.session_state:
    sample=engine.SCENARIOS[0]
    with st.spinner('Đang chuẩn bị GLiREL…'):
        st.session_state.initial_trace=engine.infer(sample['text'],sample['entities'],sample['labels'])
    st.session_state.allowed_runs={st.session_state.initial_trace['run_id']}
    st.session_state.current_run=st.session_state.initial_trace['run_id']
    st.session_state.processed_id=None
    st.session_state.reply=None

def ensure_checkpoint():
    path=ROOT/'models/glirel/pytorch_model.bin'
    if not path.exists() or path.stat().st_size!=1866504702:
        from download_assets import main
        main()

message=canvas(scenarios=engine.SCENARIOS,initial=st.session_state.initial_trace,reply=st.session_state.reply,key='glirel_canvas',default=None)
if isinstance(message,dict) and message.get('id')!=st.session_state.processed_id:
    request_id=message.get('id');status=200
    try:
        payload=message.get('payload') or {};op=message.get('op')
        if op=='infer':
            # Validate before downloading a checkpoint for arbitrary input.
            engine.prepare(payload['text'],payload['entities'],payload['labels'])
            if payload.get('fresh'):
                ensure_checkpoint()
            try:
                body=engine.infer(payload['text'],payload['entities'],payload['labels'],use_cache=not payload.get('fresh',False))
            except RuntimeError as exc:
                if 'Checkpoint' not in str(exc):raise
                ensure_checkpoint()
                body=engine.infer(payload['text'],payload['entities'],payload['labels'],use_cache=False)
            st.session_state.allowed_runs.add(body['run_id'])
            st.session_state.current_run=body['run_id']
        elif op=='neuron':
            run_id=payload.get('run_id','')
            if not re.fullmatch(r'[0-9a-f]{20}',run_id) or run_id not in st.session_state.allowed_runs:
                raise ValueError('Trace không thuộc phiên làm việc này. Hãy chạy lại input.')
            body=engine.neuron(run_id,int(payload.get('label',0)),int(payload.get('output',0)))
        else:raise ValueError('Unknown operation')
    except Exception as exc:
        status=422 if isinstance(exc,(ValueError,KeyError)) else 503
        body={'detail':str(exc)}
    st.session_state.processed_id=request_id
    st.session_state.reply={'id':request_id,'status':status,'body':body}
    st.rerun()

run_id=st.session_state.get('current_run',st.session_state.initial_trace['run_id'])
with st.container(key='trace_download'):
    with (ROOT/'checkpoints/runs'/run_id/'tensors.npz').open('rb') as data:
        st.download_button('Tải trace',data=data,file_name=f'glirel-{run_id}-tensors.npz',mime='application/octet-stream',on_click='ignore')
