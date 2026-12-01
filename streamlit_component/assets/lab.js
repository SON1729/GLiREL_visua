'use strict';
const $=id=>document.getElementById(id);
const apiFetch=(...args)=>window.GLIREL_HOST?window.GLIREL_HOST.fetch(...args):fetch(...args);
const C={bg:'#09090B',panel:'#111113',elevated:'#18181B',line:'#27272A',muted:'#A1A1AA',fg:'#F4F4F5',text:'#93A4BC',head:'#67C5F5',tail:'#F4B36A',rel:'#BAA0F4',score:'#7DD3AE',neg:'#E99A9A'};
const names=['Input','Tokenize','Encoder','Entity','Pair','Label FFN','Scoring','Decode'];
const titles=['Input & entity spans','Prompt → subtokens','Encoder → biểu diễn ngữ cảnh','BiLSTM → vector thực thể','Ghép cặp có hướng','Nhãn → không gian quan hệ','Nhân từng chiều → cộng → sigmoid','So sánh ngưỡng → quan hệ'];
const descriptions=[
 'Chọn mention và nhãn. GLiREL phân loại mọi cặp có hướng trong một lượt forward.',
 'Mỗi nhãn là một phần tử. Tokenizer tách subtoken; model giữ biểu diễn subtoken đầu tiên.',
 'Nhãn và văn bản đi qua cùng DeBERTa. Màu là giá trị hidden state thực, không phải attention.',
 'BiLSTM xử lý phần văn bản. Hai FFN chiếu đầu/cuối span; ghép, ReLU rồi chiếu về 768 chiều.',
 'Head và tail giữ thứ tự. Ghép hai vector 768 chiều rồi FFN thành một vector cặp 768 chiều.',
 'Checkpoint dùng mean([REL], nhãn), sau đó Linear → ReLU → Linear. Dropout tắt khi eval.',
 'Tích vô hướng dùng đủ 768 chiều. Sigmoid độc lập cho từng nhãn; điểm chưa được hiệu chuẩn.',
 'Giữ điểm > ngưỡng rồi lấy top-k trên từng cặp có hướng, đúng thứ tự decoder upstream.'
];
const state={data:null,step:0,progress:0,playing:false,speed:1,pair:0,label:0,element:0,layer:24,dim:0,threshold:.5,topk:1,page:0,outputPage:0,tokenPage:0,neuron:null,replayOne:false,busy:false};
window.lab={state};
let scenarios=[],lastFrame=0,lastPaint=0,svg='';
const esc=x=>String(x).replace(/[&<>"']/g,a=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[a]));
const f=(x,n=3)=>Number(x).toFixed(n), shorten=(s,n=22)=>s.length>n?s.slice(0,n-1)+'…':s;
function text(x,y,s,size=14,color=C.fg,mono=false,anchor='start',extra=''){svg+=`<text x="${x}" y="${y}" font-size="${size}" fill="${color}" style="fill:${color}" ${mono?'class="m"':''} text-anchor="${anchor}" ${extra}>${esc(s)}</text>`;}
function rect(x,y,w,h,fill=C.elevated,stroke=C.line,extra=''){svg+=`<rect x="${x}" y="${y}" width="${Math.max(0,w)}" height="${Math.max(0,h)}" fill="${fill}" stroke="${stroke}" ${extra}/>`;}
function line(x,y,xx,yy,color=C.line,extra=''){svg+=`<path d="M${x},${y} L${xx},${yy}" fill="none" stroke="${color}" ${extra}/>`;}
function arrow(x,y,xx,yy,color=C.muted){line(x,y,xx,yy,color,'marker-end="url(#arrow)" class="flow"');}
function title(x,y,s){text(x,y,s,12,C.muted,true);}
function tip(s){return `data-tip="${esc(s)}"`;}
function hit(data){return Object.entries(data).map(([k,v])=>`data-${k}="${esc(v)}"`).join(' ')+' class="clickable"';}
function valueColor(v){return v>=0?C.head:C.neg;}
function bars(x,y,values,w=300,h=150,color=null,labels=null,scale=null,tips=null){
 const max=scale||Math.max(.001,...values.map(Math.abs));
 const row=h/values.length,center=x+w*.46,half=w*.25;
 line(center,y-4,center,y+h+4,C.muted);
 values.forEach((v,i)=>{let len=Math.abs(v)/max*half,yy=y+i*row;rect(v>=0?center:center-len,yy+3,len,Math.max(3,row-6),color||valueColor(v),'none',tip(tips?tips[i]:`${labels?labels[i]:'d'+i}: ${v}`));text(x,yy+row*.67,labels?labels[i]:'d'+i,11,C.muted,true);text(x+w,yy+row*.67,f(v),11,C.fg,true,'end');});
 text(center-half,y+h+18,f(-max,2),10,C.muted,true,'middle');text(center,y+h+18,'0',10,C.muted,true,'middle');text(center+half,y+h+18,f(max,2),10,C.muted,true,'middle');
}
function vector(x,y,values,w,color=C.head,count=12){
 const vals=values.slice(0,count),gap=3,cw=(w-gap*(count-1))/count,max=Math.max(.001,...vals.map(Math.abs));
 vals.forEach((v,i)=>{rect(x+i*(cw+gap),y,cw,30,C.elevated,C.line,tip(`d${i}: ${v}`));rect(x+i*(cw+gap)+2,y+28-24*Math.abs(v)/max,cw-4,24*Math.abs(v)/max,v>=0?color:C.neg,'none');});
}
function side(lines,y=36){line(840,12,840,358);let yy=y;for(const [a,b,c]of lines){title(864,yy,a);text(864,yy+24,b,18,c||C.fg,true);yy+=72;}}
function selected(){let d=state.data;return {d,u:d.pairs[state.pair][0],v:d.pairs[state.pair][1],c:state.label};}
function tokenRole(i){const {d,u,v}=selected();if(i>=d.entities[u].start&&i<=d.entities[u].end)return C.head;if(i>=d.entities[v].start&&i<=d.entities[v].end)return C.tail;return C.text;}
function tokenPages(d){let pages=[[]],x=0,y=40;d.tokens.forEach((s,i)=>{const w=Math.min(220,Math.max(32,s.length*8.4+20));if(x+w>805){x=0;y+=50;}if(y>90){pages.push([]);x=0;y=40;}pages[pages.length-1].push({s,i,x,y,w});x+=w+7;});return pages;}
function elementPages(d){let pages=[[]],x=0,y=36;d.elements.forEach((s,i)=>{let w=Math.min(270,Math.max(34,s.length*7+18));if(x+w>804){x=0;y+=41;}if(y>118){pages.push([]);x=0;y=36;}pages[pages.length-1].push({s,i,w,x,y});x+=w+5;});return pages;}
function sceneInput(){
 const{d,u,v}=selected(),pages=tokenPages(d);title(0,22,`VĂN BẢN · chỉ số token 0-based${pages.length>1?' · trang '+(state.tokenPage+1)+'/'+pages.length:''}`);
 (pages[state.tokenPage]||pages[0]).forEach(({s,i,x,y,w})=>{rect(x,y,w,35,C.elevated,tokenRole(i),`${hit({token:i})} ${tip(s)}`);text(x+10,y+22,shorten(s,23),13,tokenRole(i),true);text(x+2,y-4,i,10,C.muted,true);});
 let base=172;title(0,base,'ENTITY SPANS · đầu và cuối đều inclusive');
 d.entities.forEach((e,i)=>{let yy=base+26+i*(d.entities.length>6?21:27);let role=i===u?C.head:i===v?C.tail:C.text;text(0,yy,'e'+i,12,role,true);text(44,yy,shorten(e.text,28),14,role,false,'start',tip(e.text));text(300,yy,`[${e.start}, ${e.end}]`,12,C.muted,true);text(425,yy,i===u?'HEAD':i===v?'TAIL':'mention riêng',11,role,true);line(0,yy+8,770,yy+8);});
 side([['THỰC THỂ / NHÃN',`${d.entities.length} / ${d.labels.length}`],['CẶP CÓ HƯỚNG',`${d.entities.length} × ${d.entities.length-1} = ${d.pairs.length}`],['ĐIỂM ĐƯỢC TÍNH',`${d.pairs.length} × ${d.labels.length} = ${d.pairs.length*d.labels.length}`],['CẶP ĐANG CHỌN',`e${u} → e${v}`,C.head]]);
}
function sceneTokenize(){
 const{d}=selected(),pages=elementPages(d),page=pages.findIndex(p=>p.some(e=>e.i===state.element));title(0,20,`PROMPT + TEXT · chọn phần tử${pages.length>1?' · cửa sổ '+(page+1)+'/'+pages.length:''}`);
 (pages[page]||pages[0]).forEach(({s,i,w,x,y})=>{let color=i<d.prompt_length-1?C.rel:i===d.prompt_length-1?C.muted:tokenRole(i-d.prompt_length);rect(x,y,w,29,i===state.element?'#27272A':C.elevated,color,hit({element:i}));text(x+8,y+19,shorten(s,34),12,color,true);});
 const indices=d.word_ids.map((w,i)=>w===state.element?i:-1).filter(i=>i>=0),first=indices[0];title(0,184,'MỘT PHẦN TỬ → CÁC SUBTOKEN');rect(0,199,220,30,C.elevated,C.text);text(12,219,shorten(d.elements[state.element],26),13,C.text,true);
 let xx=0;indices.slice(0,6).forEach((j,i)=>{let w=Math.min(120,Math.max(80,d.subtokens[j].length*9+18));svg+=`<path d="M110,230 V240 H${xx+w/2} V260" fill="none" stroke="${i===0?C.score:C.muted}" marker-end="url(#arrow)" class="flow"/>`;rect(xx,263,w,35,C.elevated,i===0?C.score:C.line,tip(`input_ids[${j}] = ${d.input_ids[j]}\nword_id = ${state.element}\n${d.subtokens[j]}`));text(xx+8,285,shorten(d.subtokens[j],12),13,i===0?C.score:C.muted,true);text(xx+8,317,'id '+d.input_ids[j],11,C.muted,true);xx+=w+12;});
 arrow(20,323,20,345,C.score);text(42,350,indices.length>6?`Hiển thị 6 / ${indices.length} subtokens · đầy đủ trong trace. Giữ subtoken đầu.`:'Giữ hidden state của subtoken đầu; không lấy trung bình các subtoken.',12,C.score);
 side([['PHẦN TỬ → SUBTOKEN',`${d.elements.length} → ${d.input_ids.length}`],['PHẦN TỬ ĐANG CHỌN',String(state.element),C.rel],['FIRST SUBTOKEN',first===undefined?'—':`${first} · ${d.input_ids[first]}`,C.score],['POOLING','first → 1024 → 768']]);
}
function sceneEncoder(){
 const{d}=selected(),layer=Math.min(state.layer,d.encoder_layers),values=d.layer_slices[layer],start=Math.floor(state.element/13)*13;
 title(0,18,`DEBERTA · layer ${layer}/${d.encoder_layers} · 24 chiều đầu / ${d.encoder_dimension}`);
 let rows=d.elements.slice(start,start+13),max=Math.max(.001,...values.flat().map(Math.abs));
 for(let j=0;j<24;j++)text(198+j*25.5,39,j,9,C.muted,true,'middle');
 rows.forEach((s,k)=>{let idx=start+k,sub=d.word_ids.indexOf(idx),yy=48+k*21;let color=idx<d.prompt_length-1?C.rel:idx===d.prompt_length-1?C.muted:tokenRole(idx-d.prompt_length);text(0,yy+13,shorten(s,23),12,color,true);if(sub<0)return;values[sub].forEach((v,j)=>{let opacity=.12+.88*Math.abs(v)/max;rect(186+j*25.5,yy,23,18,valueColor(v),'none',`${hit({element:idx})} opacity="${opacity}" ${tip(`element ${idx}, subtoken ${sub}, layer ${layer}, d${j}\n${v}`)}`);});});
 text(0,344,'Ô màu = hidden state có dấu · tooltip giữ giá trị thật · cùng thang trong lớp.',12,C.muted);
 const i=d.word_ids.indexOf(state.element),slice=values[i]||[];side([['PHẦN TỬ',shorten(d.elements[state.element],26),C.rel],['LAYER THỰC',`${layer} / ${d.encoder_layers}`],['L2 · SLICE 24 CHIỀU',f(Math.hypot(...slice),4)],['PROJECTION','1024 → 768',C.text]]);
}
function sceneEntity(){
 const{d,u}=selected(),e=d.entities[u],a=d.vectors.pooled_projected[d.prompt_length+e.start],b=d.vectors.lstm[e.start];
 title(0,20,`HEAD e${u} · ${e.text} · span [${e.start},${e.end}]`);
 title(0,60,'ENCODER + PROJECTION');title(280,60,'BILSTM');
 let both=[...a.slice(0,6),...b.slice(0,6)],scale=Math.max(...both.map(Math.abs));bars(0,80,a.slice(0,6),205,156,C.text,null,scale);bars(280,80,b.slice(0,6),205,156,C.head,null,scale);arrow(228,155,259,155);
 title(550,60,'SPAN ENDPOINTS');rect(550,80,250,52,C.elevated,C.head);text(564,101,`start · token ${e.start}`,12,C.head,true);text(564,119,'FFN_start(h_start)',12,C.muted,true);rect(550,162,250,52,C.elevated,C.tail);text(564,183,`end · token ${e.end}`,12,C.tail,true);text(564,201,'FFN_end(h_end)',12,C.muted,true);
 arrow(500,110,545,106,C.head);arrow(500,192,545,188,C.tail);svg+=`<path d="M800,106 H820 V242 H750 V256" fill="none" stroke="${C.head}" marker-end="url(#arrow)" class="flow"/>`;arrow(650,216,650,256,C.tail);rect(550,260,250,56,C.elevated,C.head,'class="gather"');text(675,281,'concat → ReLU → FFN',13,C.head,true,'middle');text(675,302,'1536 → 768',12,C.muted,true,'middle');
 title(0,294,'VECTOR THỰC THỂ · 12 chiều đầu');vector(0,307,d.vectors.entities[u],488,C.head);text(0,359,'Hai biểu đồ dùng chung trục; chọn cặp khác để đổi head.',12,C.muted);
 side([['H_START · d0',f(d.vectors.lstm[e.start][0],6),C.head],['START FFN · d0',f(d.vectors.start_projected[e.start][0],6),C.head],['END FFN · d0',f(d.vectors.end_projected[e.end][0],6),C.tail],['ENTITY e'+u+' · d0',f(d.vectors.entities[u][0],6),C.score]]);
}
function scenePair(){
 const{d,u,v}=selected(),n=d.entities.length,cell=Math.min(42,230/n);title(0,22,'CẶP CÓ HƯỚNG · chọn ô để đổi cặp');
 for(let j=0;j<n;j++)text(58+j*cell+cell/2,50,'e'+j,11,C.tail,true,'middle');
 for(let i=0;i<n;i++){text(8,74+i*cell,'e'+i,11,C.head,true);for(let j=0;j<n;j++){let p=d.pairs.findIndex(([a,b])=>a===i&&b===j);rect(58+j*cell,58+i*cell,cell-3,cell-3,p===state.pair?'#274251':C.elevated,i===j?C.line:p===state.pair?C.head:C.line,p<0?'':hit({pair:p}));text(58+j*cell+(cell-3)/2,58+i*cell+cell*.6,i===j?'×':String(p),11,i===j?C.muted:C.fg,true,'middle');}}
 title(390,22,`HEAD e${u} · ${shorten(d.entities[u].text,26)}`);vector(390,36,d.vectors.entities[u],392,C.head);title(390,108,`TAIL e${v} · ${shorten(d.entities[v].text,26)}`);vector(390,122,d.vectors.entities[v],392,C.tail);
 svg+=`<path d="M390,51 H356 V230 H386" fill="none" stroke="${C.head}" marker-end="url(#arrow)" class="flow"/>`;arrow(688,156,688,205,C.tail);
 rect(390,209,392,42,C.elevated,C.line,'class="gather"');rect(391,210,194,40,'#172A34','none');rect(586,210,195,40,'#35291C','none');text(488,235,'e_head [768]',13,C.head,true,'middle');text(684,235,'e_tail [768]',13,C.tail,true,'middle');
 arrow(586,254,586,280);text(586,300,'FFN · 1536 → 768',14,C.muted,true,'middle');vector(390,318,d.vectors.pairs[state.pair],392,C.score);
 side([['CẶP',`e${u} → e${v}`,C.head],['SELF-PAIRS','bị loại (u ≠ v)'],['PAIR VECTOR · d0',f(d.vectors.pairs[state.pair][0],6),C.score],['REFINEMENT','tắt trong checkpoint']]);
}
function sceneLabel(){
 const{d,c}=selected(),p=d.vectors.pooled_projected[2*c],q=d.vectors.pooled_projected[2*c+1],mean=d.vectors.label_mean[c];
 title(0,18,'[REL] / NHÃN · 8 chiều đầu');let scale=Math.max(...p.slice(0,8).map(Math.abs),...q.slice(0,8).map(Math.abs),...mean.slice(0,8).map(Math.abs));
 bars(0,42,p.slice(0,8),225,176,C.rel,null,scale);bars(284,42,q.slice(0,8),225,176,C.rel,null,scale);text(256,130,'+',20,C.rel,true,'middle');text(256,249,'mean / 2',12,C.muted,true,'middle');arrow(256,258,256,278);vector(0,294,mean,510,C.rel);text(0,351,'Mean trên hai phần tử đã pooling; không mean mọi subtoken.',12,C.muted);
 title(550,18,`FFN · NEURON ĐẦU RA d${state.dim}`);
 if(state.neuron){let z=state.neuron,indices=z.products.map((p,i)=>i).sort((a,b)=>Math.abs(z.products[b])-Math.abs(z.products[a])).slice(0,8);bars(550,44,indices.map(i=>z.products[i]),248,176,null,indices.map(i=>'h'+i),null,indices.map(i=>`h${i}: activation=${z.activation[i]} × weight=${z.weight[i]} = ${z.products[i]}`));text(550,257,'Top 8 đóng góp xᵢ × wᵢ',12,C.muted);text(550,284,'Σ 3072 tích + bias',13,C.rel,true);text(550,309,`${f(z.sum,5)} + ${f(z.bias,5)}`,13,C.fg,true);text(550,344,'= '+f(z.output,6),21,C.score,true);}
 else{text(550,130,'Đang đọc trọng số thật…',13,C.muted);}
 side([['NHÃN',shorten(d.labels[c],26),C.rel],['FFN','768 → 3072 → 768'],['DROPOUT','tắt · eval()'],['LABEL VECTOR · d'+state.dim,f(d.label_vectors[c][state.dim],6),C.score]]);
}
function sceneScore(){
 const{d,c}=selected(),pair=d.pair_vectors[state.pair],label=d.label_vectors[c],products=pair.map((v,i)=>v*label[i]),start=state.dim*12,vs=products.slice(start,start+12),labels=vs.map((v,i)=>'d'+(start+i));
 title(0,20,`κ_pair × q_label · chiều ${start}–${start+11} / 768`);bars(0,46,vs,410,224,null,labels,null,vs.map((v,i)=>`d${start+i}: κ=${pair[start+i]} × q=${label[start+i]} = ${v}`));
 let shown=vs.reduce((a,b)=>a+b,0),total=products.reduce((a,b)=>a+b,0),z=d.logits[state.pair][c],score=d.scores[state.pair][c];
 title(470,20,'CỘNG ĐỦ 768 CHIỀU');rect(470,48,338,58,C.elevated,C.line);text(485,71,`Σ ${vs.length} chiều đang xem: ${f(shown,5)}`,12,C.text,true);text(485,92,`Σ phần còn lại: ${f(total-shown,5)}`,12,C.muted,true);arrow(638,109,638,129);text(638,154,`logit z = ${f(z,6)}`,18,C.fg,true,'middle');
 line(475,264,804,264,C.line);line(475,177,475,264,C.line);let points=[];for(let i=0;i<=100;i++){let xx=-12+24*i/100,yy=1/(1+Math.exp(-xx));points.push(`${475+i*3.29},${264-yy*77}`);}svg+=`<polyline points="${points.join(' ')}" fill="none" stroke="${C.score}" stroke-width="2"/>`;
 let zx=475+(Math.min(12,Math.max(-12,z))+12)/24*329,sy=264-score*77;line(475,264-state.threshold*77,804,264-state.threshold*77,C.muted,'stroke-dasharray="4 4"');svg+=`<circle cx="${zx}" cy="${sy}" r="5" fill="${C.score}"/>`;text(475,283,'−12',10,C.muted,true);text(804,283,'+12',10,C.muted,true,'end');text(795,264-state.threshold*77-5,'τ',11,C.muted,true,'end');
 text(0,332,'Mỗi bar là một phép nhân thật; đổi cửa sổ chiều để xem đóng góp khác.',12,C.muted);text(470,332,`σ(z) = ${f(score,6)}`,24,C.score,true);rect(470,347,338*score,4,C.score,'none');
 side([['CẶP / NHÃN',`#${state.pair} / #${c}`],['DOT RECONSTRUCTION',f(Math.abs(total-z),8)],['NGƯỠNG τ',f(state.threshold,2)],['SO SÁNH',score>state.threshold?'giữ (> τ)':'loại (≤ τ)',score>state.threshold?C.score:C.muted]]);
}
function decoded(){const d=state.data,rows=[];d.scores.forEach((ss,p)=>{let cc=ss.map((s,c)=>c).sort((a,b)=>ss[b]-ss[a]).filter(c=>ss[c]>state.threshold);if(state.topk>0)cc=cc.slice(0,state.topk);cc.forEach(c=>rows.push({p,c,s:ss[c]}));});return rows.sort((a,b)=>b.s-a.s);}
function sceneDecode(){
 const{d}=selected(),rows=decoded(),cols=d.labels.length,w=390/cols,page=state.page*12;
 title(0,18,'MA TRẬN ĐIỂM SIGMOID · cùng trục [0,1]');
 d.labels.forEach((label,c)=>text(175+c*w+w/2,45,shorten(label,Math.floor(15/cols*4)),10,C.rel,true,'middle',tip(label)));
 d.pairs.slice(page,page+12).forEach(([u,v],k)=>{let p=page+k,y=58+k*23;text(0,y+14,`e${u} → e${v}`,12,C.text,true);d.labels.forEach((lab,c)=>{let score=d.scores[p][c];rect(175+c*w,y,w-5,20,C.elevated,p===state.pair&&c===state.label?C.fg:C.line,hit({pair:p,label:c}));rect(176+c*w,y+17,(w-7)*score,2,score>state.threshold?C.score:C.muted,'none');text(175+c*w+w/2-2,y+13,f(score,3),11,score>state.threshold?C.score:C.muted,true,'middle',`${hit({pair:p,label:c})} ${tip('logit '+d.logits[p][c])}`);});});
 line(603,10,603,352);title(630,18,`QUAN HỆ GIỮ LẠI · ${rows.length}`);
 if(rows.length===0){text(630,94,'Không có quan hệ vượt ngưỡng.',16,C.muted);text(630,124,'Giảm τ để kiểm tra các ứng viên.',13,C.muted);}
 state.outputPage=Math.min(state.outputPage,Math.max(0,Math.ceil(rows.length/7)-1));rows.slice(state.outputPage*7,state.outputPage*7+7).forEach((r,k)=>{let[u,v]=d.pairs[r.p],y=48+k*43;rect(630,y-16,566,38,C.panel,C.line,hit({pair:r.p,label:r.c}));text(642,y,shorten(d.entities[u].text,21),13,C.head);text(1190,y,f(r.s,4),13,C.score,true,'end');text(817,y,shorten(d.entities[v].text,23),13,C.tail);text(642,y+16,shorten(`e${u} → ${d.labels[r.c]} → e${v}`,70),11,C.rel,true,'start',tip(d.labels[r.c]));});
 text(0,359,`>${f(state.threshold,2)} · top-k ${state.topk||'tất cả'} / cặp · ${rows.length} kết quả`,12,C.muted,true);
}
function extras(){let d=state.data,s=state.step,html='';
 if(s===0&&tokenPages(d).length>1)html+=`<select id="tokens-page" aria-label="Trang token">${tokenPages(d).map((p,i)=>`<option value="${i}" ${i===state.tokenPage?'selected':''}>Token ${p[0].i}–${p[p.length-1].i}</option>`).join('')}</select>`;
 if(s===1||s===2)html+=`<select id="element-select" aria-label="Chọn phần tử">${d.elements.map((e,i)=>`<option value="${i}" ${i===state.element?'selected':''}>${i} · ${esc(shorten(e,28))}</option>`).join('')}</select>`;
 if(s===2)html+=`<select id="layer-select" aria-label="Chọn lớp encoder">${Array.from({length:d.encoder_layers+1},(_,i)=>`<option value="${i}" ${i===state.layer?'selected':''}>Layer ${i}</option>`).join('')}</select>`;
 if(s===5)html+=`<select id="dim-select" aria-label="Chọn neuron">${Array.from({length:24},(_,i)=>`<option value="${i}" ${i===state.dim?'selected':''}>Neuron d${i}</option>`).join('')}</select>`;
 if(s===6)html+=`<select id="dim-select" aria-label="Chọn cửa sổ chiều">${Array.from({length:64},(_,i)=>`<option value="${i}" ${i===state.dim?'selected':''}>d${i*12}–${i*12+11}</option>`).join('')}</select>`;
 if(s>=6)html+=`<label for="tau">τ <span id="tau-value">${f(state.threshold,2)}</span></label><input id="tau" aria-label="Ngưỡng sigmoid" type="range" min="0" max="1" step=".01" value="${state.threshold}">`;
 if(s===7){html+=`<select id="topk" aria-label="Top-k mỗi cặp"><option value="1" ${state.topk===1?'selected':''}>top-1 / cặp</option><option value="2" ${state.topk===2?'selected':''}>top-2 / cặp</option><option value="0" ${state.topk===0?'selected':''}>mọi nhãn</option></select>`;if(d.pairs.length>12)html+=`<select id="page" aria-label="Trang ma trận">${Array.from({length:Math.ceil(d.pairs.length/12)},(_,i)=>`<option value="${i}" ${state.page===i?'selected':''}>Cặp ${i*12}–${Math.min(d.pairs.length-1,i*12+11)}</option>`).join('')}</select>`;}
 if(s===7&&decoded().length>7)html+=`<select id="output-page" aria-label="Trang kết quả">${Array.from({length:Math.ceil(decoded().length/7)},(_,i)=>`<option value="${i}" ${state.outputPage===i?'selected':''}>Kết quả ${i*7+1}–${Math.min(decoded().length,i*7+7)}</option>`).join('')}</select>`;
 $('extra').innerHTML=html;
 for(let[id,key]of[['element-select','element'],['layer-select','layer'],['dim-select','dim'],['topk','topk'],['page','page'],['tokens-page','tokenPage'],['output-page','outputPage']])if($(id))$(id).onchange=e=>{state[key]=+e.target.value;if(id==='topk')state.outputPage=0;if(s===5){state.neuron=null;draw();fetchNeuron();}else render();};
 if($('tau')){$('tau').oninput=e=>{state.threshold=+e.target.value;state.outputPage=0;$('tau-value').textContent=f(state.threshold,2);draw();};$('tau').onchange=()=>extras();}
}
function draw(){if(!state.data)return;svg=`<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="${C.muted}"/></marker></defs>`;
 [sceneInput,sceneTokenize,sceneEncoder,sceneEntity,scenePair,sceneLabel,sceneScore,sceneDecode][state.step]();$('viz').innerHTML=svg;
 $('evidence').textContent=state.step===7?`${decoded().length} quan hệ · τ=${f(state.threshold,2)}`:`trace ${state.data.run_id.slice(0,8)} · giá trị thật`;
 $('viz').querySelectorAll('[data-pair],[data-token],[data-element]').forEach(el=>el.addEventListener('click',()=>{if(el.dataset.pair!==undefined){state.pair=+el.dataset.pair;$('pair').value=state.pair;}if(el.dataset.label!==undefined){state.label=+el.dataset.label;$('label').value=state.label;fetchNeuron();}if(el.dataset.element!==undefined)state.element=+el.dataset.element;if(el.dataset.token!==undefined){state.element=state.data.prompt_length+(+el.dataset.token);setStep(1);return;}render();}));
 $('viz').querySelectorAll('[data-tip]').forEach(el=>{el.onpointermove=e=>{let t=$('tooltip');t.textContent=el.dataset.tip;t.style.display='block';t.style.left=Math.min(innerWidth-360,e.clientX+12)+'px';t.style.top=Math.min(innerHeight-90,e.clientY+12)+'px';};el.onpointerleave=()=>$('tooltip').style.display='none';});
}
function render(){if(!state.data)return;$('scene-title').textContent=titles[state.step];$('scene-desc').textContent=descriptions[state.step];$('step-index').textContent=`0${state.step+1} / 08`;document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('active',i===state.step));extras();draw();}
async function fetchNeuron(){if(!state.data)return;const run=state.data.run_id,c=state.label,dim=state.step===5?Math.min(23,state.dim):0;try{let r=await apiFetch(`/api/neuron/${run}?label=${c}&output=${dim}`);if(!r.ok)throw Error();let n=await r.json();if(state.data.run_id===run&&state.label===c&&(state.step!==5||state.dim===dim)){state.neuron=n;if(state.step===5)draw();}}catch{state.neuron=null;}}
function setStep(s,p=0){state.step=Math.max(0,Math.min(7,s));state.progress=p;state.dim=0;if(state.step===5)fetchNeuron();render();updateTransport();}
function play(value=!state.playing){state.playing=value;if(value)lastFrame=0;if(!value)state.replayOne=false;document.body.classList.toggle('playing',value);$('play').textContent=value?'Ⅱ Pause':'▶ Play';$('play-status').textContent=value?'Đang phát · '+state.speed+'×':'Tạm dừng · dùng ← → hoặc Space';}
function updateTransport(){$('scrubber').value=state.step+state.progress;$('time').textContent='00:'+String(Math.floor((state.step+state.progress)*6)).padStart(2,'0');}
function tick(t){
 let dt=lastFrame?Math.max(0,t-lastFrame):0;lastFrame=t;
 if(state.playing&&state.data&&!state.busy){
   state.progress+=dt/6000*state.speed;
   while(state.progress>=1){
     if(state.replayOne||state.step===7){state.progress=.999;play(false);break;}
     const carry=state.progress-1;setStep(state.step+1,carry);
   }
   if(state.step===2&&t-lastPaint>100){state.layer=Math.min(state.data.encoder_layers,Math.floor(state.progress*(state.data.encoder_layers+1)));if($('layer-select'))$('layer-select').value=state.layer;draw();lastPaint=t;}
   if(state.step===6&&t-lastPaint>100){state.dim=Math.min(63,Math.floor(state.progress*64));if($('dim-select'))$('dim-select').value=state.dim;draw();lastPaint=t;}
   updateTransport();
 }
 requestAnimationFrame(tick);
}

async function runInput(input){if(state.busy)return;state.busy=true;play(false);$('run').disabled=true;$('apply').disabled=true;$('status').textContent='Đang chạy checkpoint CPU và lưu tensor…';$('editor-error').textContent='';try{let r=await apiFetch('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(input)});let d=await r.json();if(!r.ok)throw new Error(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail));state.data=d;state.pair=0;state.label=0;state.element=d.prompt_length;state.layer=d.encoder_layers;state.neuron=null;state.page=0;state.outputPage=0;state.tokenPage=0;const best=d.scores.flat().indexOf(Math.max(...d.scores.flat()));state.pair=Math.floor(best/d.labels.length);state.label=best%d.labels.length;
 $('pair').innerHTML=d.pairs.map(([u,v],i)=>`<option value="${i}" ${state.pair===i?'selected':''}>e${u} ${esc(shorten(d.entities[u].text,16))} → e${v} ${esc(shorten(d.entities[v].text,16))}</option>`).join('');$('label').innerHTML=d.labels.map((s,i)=>`<option value="${i}" ${state.label===i?'selected':''}>${esc(s)}</option>`).join('');
 const scenarioIndex=scenarios.findIndex(s=>s.text===d.text&&s.entities===d.entity_input&&s.labels===d.label_input);if(scenarioIndex<0){if(!$('scenario').querySelector('[value=custom]')){const opt=document.createElement('option');opt.value='custom';opt.textContent='Input tùy chỉnh';opt.disabled=true;$('scenario').append(opt);}$('scenario').value='custom';}else $('scenario').value=String(scenarioIndex);$('sentence').textContent=d.text;$('input-details').textContent=`${d.tokens.length} token · ${d.entities.length} entity mentions · ${d.pairs.length} cặp · ${d.labels.length} nhãn`;$('runmeta').textContent=(d.cache_hit?'Replay tensor thật':'Live CPU')+' · '+Math.round(d.elapsed_ms)+' ms';$('traceid').textContent=d.run_id.slice(0,12);$('mode').textContent=window.GLIREL_HOST?(d.cache_hit?'Trace checkpoint thật':'Checkpoint thật · CPU'):'Checkpoint thật · offline';$('status').textContent=`Đã lưu trace · decoder upstream Δ=${d.public_decoder_max_error} · ${d.input_ids.length} subtokens`;$('editor').close();setStep(0);fetchNeuron();}catch(e){$('status').textContent=e.message;$('editor-error').textContent=e.message;if(!state.data){$('scene-title').textContent='Chưa có kết quả inference';$('scene-desc').textContent=e.message;}}finally{state.busy=false;$('run').disabled=false;$('apply').disabled=false;}}
function editor(){let d=state.data,s=scenarios[+$('scenario').value||0];$('text-input').value=d?d.text:s.text;$('entities-input').value=d?d.entity_input:s.entities;$('labels-input').value=d?d.label_input:s.labels;$('editor-error').textContent='';$('editor').showModal();}
names.forEach((name,i)=>{let b=document.createElement('button');b.innerHTML=`<span>0${i+1}</span>${name}`;b.onclick=()=>{play(false);setStep(i);};$('steps').append(b);});
$('play').onclick=()=>{if(state.step===7&&state.progress>.99)setStep(0);play();};$('reset').onclick=()=>{state.replayOne=false;setStep(0);play(true);};$('replay').onclick=()=>{state.replayOne=true;setStep(state.step);play(true);};$('prev').onclick=()=>{play(false);setStep(state.step-1);};$('next').onclick=()=>{play(false);setStep(state.step+1);};$('scrubber').oninput=e=>{play(false);let v=+e.target.value;if(Math.floor(v)!==state.step)setStep(Math.floor(v),v%1);else{state.progress=v%1;updateTransport();}if(state.step===2){state.layer=Math.min(state.data.encoder_layers,Math.floor(state.progress*25));render();}if(state.step===6){state.dim=Math.min(63,Math.floor(state.progress*64));render();}};$('speed').onchange=e=>{state.speed=+e.target.value;play(state.playing);};
$('pair').onchange=e=>{state.pair=+e.target.value;render();};$('label').onchange=e=>{state.label=+e.target.value;state.neuron=null;fetchNeuron();render();};$('edit').onclick=editor;$('apply').onclick=()=>runInput({text:$('text-input').value,entities:$('entities-input').value,labels:$('labels-input').value});$('run').onclick=()=>{let d=state.data,s=scenarios[+$('scenario').value||0];runInput(d?{text:d.text,entities:d.entity_input,labels:d.label_input,fresh:true}:s);};
$('scenario').onchange=e=>runInput(scenarios[+e.target.value]);$('appendix').onclick=()=>$('technical').showModal();$('close-tech').onclick=()=>$('technical').close();$('export').onclick=()=>{if(!state.data)return;if(window.GLIREL_HOST){window.GLIREL_HOST.download(state.data.run_id);return;}let a=document.createElement('a');a.href=`/api/trace/${state.data.run_id}/tensors.npz`;a.download='';a.click();};
document.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||document.querySelector('dialog[open]'))return;if(e.code==='Space'){e.preventDefault();play();}if(e.code==='ArrowRight'){play(false);setStep(state.step+1);}if(e.code==='ArrowLeft'){play(false);setStep(state.step-1);}});
async function init(){try{scenarios=await(await apiFetch('/api/scenarios')).json();$('scenario').innerHTML=scenarios.map((s,i)=>`<option value="${i}">${esc(s.name)}</option>`).join('');await runInput(scenarios[0]);}catch(e){$('status').textContent=e.message;}}init();requestAnimationFrame(tick);
