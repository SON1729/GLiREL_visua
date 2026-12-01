// Streamlit component protocol. Every computation remains on the Python backend.
(()=>{
 let readyResolve,args={},inflight=null,queue=[],counter=0;
 const ready=new Promise(resolve=>readyResolve=resolve);
 const post=(type,extra={})=>parent.postMessage({isStreamlitMessage:true,type,...extra},'*');
 function height(){let h=720;try{h=parent.innerHeight;}catch{}post('streamlit:setFrameHeight',{height:h});}
 function pump(){if(inflight||!queue.length)return;inflight=queue.shift();post('streamlit:setComponentValue',{value:{id:inflight.id,op:inflight.op,payload:inflight.payload},dataType:'json'});}
 function request(op,payload){return new Promise((resolve,reject)=>{queue.push({id:Date.now()+'-'+(++counter),op,payload,resolve,reject});pump();});}
 const response=(body,status=200)=>({ok:status>=200&&status<300,status,json:async()=>body});
 addEventListener('message',event=>{
   if(event.source!==parent||event.data?.type!=='streamlit:render')return;
   args=event.data.args||{};readyResolve();height();
   const reply=args.reply;
   if(inflight&&reply?.id===inflight.id){const task=inflight;inflight=null;task.resolve(reply);pump();}
 });
 window.GLIREL_HOST={
   async fetch(url,options={}){
     await ready;
     if(url==='/api/scenarios')return response(args.scenarios);
     let op,payload;
     if(url==='/api/infer'){op='infer';payload=JSON.parse(options.body);const d=args.initial;if(d&&!payload.fresh&&d.text===payload.text&&d.entity_input===payload.entities&&d.label_input===payload.labels)return response(d);}
     else if(url.startsWith('/api/neuron/')){const u=new URL(url,location.origin);op='neuron';payload={run_id:u.pathname.split('/').pop(),label:Number(u.searchParams.get('label')),output:Number(u.searchParams.get('output'))};}
     else return response({detail:'Unsupported operation'},404);
     const reply=await request(op,payload);return response(reply.body,reply.status);
   },
   download(){parent.document.querySelector('.st-key-trace_download button')?.click();}
 };
 post('streamlit:componentReady',{apiVersion:1});height();addEventListener('resize',height);
})();
