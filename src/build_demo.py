from pathlib import Path
import json, html, sys

from src.kg_data import build_kg
from src.llm import REL_LABELS
ROOT=Path(__file__).resolve().parents[1]
e=json.loads((ROOT/'results/experiment.json').read_text(encoding='utf-8'))
kg=build_kg()
order=['BFS','A*_manual','A*_GA','A*_GA+LLM','A*_GA+rules','A*_GA+ML','Hybrid','MCTS','MCTS+LLM']
summ={k:{'accuracy':round(v['accuracy']*100,1),'expanded':round(v['avg_expanded'],1),'redundant':round(v['avg_redundant_ratio']*100,1)} for k,v in e['main']['summary'].items() if k in order}
samples=[]
for s in e['tree_samples']:
    m={}
    for name,d in s['methods'].items():
        m[name]={'path':[kg.label(x) for x in d['path']], 'relations':[REL_LABELS.get(r,r) for r in d['relations']], 'expanded':d['expanded']}
    samples.append({'qid':s['qid'],'question':s['question'],'pattern':s['pattern'],'hops':s['hops'],'gold':[kg.label(x) for x in s['gold_answers']],'methods':m})
data={'meta':e['meta'],'summary':summ,'samples':samples}
payload=json.dumps(data,ensure_ascii=False)
html_text='''<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>知识图谱多跳推理的混合路径搜索 · 演示</title>
<style>
:root{--ink:#172033;--muted:#5c6b82;--line:#dce4ef;--blue:#2255a4;--pale:#eef5ff;--green:#0f766e;--bg:#f6f8fc}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font-family:'Microsoft YaHei','Noto Sans CJK SC',Arial,sans-serif;line-height:1.65}
.wrap{max-width:1120px;margin:auto;padding:32px 28px 48px}
.eyebrow{letter-spacing:.12em;color:var(--blue);font-weight:700;font-size:13px} h1{font-size:38px;line-height:1.25;margin:8px 0 6px} .lead{color:var(--muted);font-size:17px;margin:0 0 20px}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0 26px}.stat{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 18px;min-width:170px} .stat b{display:block;font-size:22px;color:var(--blue)} .stat span{font-size:13px;color:var(--muted)}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 14px}.tab{border:1px solid #b8c9e4;background:#fff;color:#24415f;border-radius:9px;padding:9px 15px;font-size:14px;cursor:pointer;font-weight:600}.tab.active{background:var(--blue);color:white;border-color:var(--blue)}
.panel{background:white;border:1px solid var(--line);border-radius:16px;padding:24px;box-shadow:0 8px 24px rgba(31,63,103,.06)}
.qmeta{font-size:13px;color:var(--blue);font-weight:700}.question{font-size:22px;line-height:1.55;margin:5px 0 8px}.gold{font-size:14px;color:#38516c;margin-bottom:15px} .gold b{color:var(--green)}
.methods{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.method{border:1px solid var(--line);border-radius:12px;padding:16px;background:#fbfdff}.method h3{margin:0 0 3px;font-size:18px}.metric{font-size:13px;color:var(--muted);margin-bottom:10px}.bar{height:9px;background:#e7edf6;border-radius:9px;overflow:hidden;margin:7px 0 12px}.bar>i{display:block;height:100%;background:linear-gradient(90deg,#3a75c4,#7cb7ed)}
.path{display:flex;flex-wrap:wrap;align-items:center;gap:5px;font-size:12px}.node{background:var(--pale);border:1px solid #bdd4f2;border-radius:5px;padding:3px 6px;color:#153c6e}.rel{color:#75859a;font-size:11px}
.legend{font-size:13px;color:var(--muted);margin:8px 0 22px}
h2{font-size:25px;margin:30px 0 12px} table{width:100%;border-collapse:collapse;background:#fff;font-size:14px} th,td{padding:9px 12px;border-bottom:1px solid var(--line);text-align:right} th:first-child,td:first-child{text-align:left} th{background:#eaf1fb;color:#23466d} .good{color:var(--green);font-weight:700}
.footer{margin-top:24px;color:var(--muted);font-size:13px}.footer code{background:#e9eff8;padding:1px 5px;border-radius:4px} .note{background:#fff8df;border:1px solid #f1dea0;border-radius:9px;padding:10px 14px;color:#614f1f;font-size:13px;margin:16px 0}
a{color:var(--blue)} @media(max-width:800px){.methods{grid-template-columns:1fr}h1{font-size:29px}}

.wrap{padding-top:18px}h1{font-size:31px}.lead{margin:4px 0}.stats{margin:12px 0 16px}.stat{padding:10px 15px}.stat b{font-size:22px}
.tabs{align-items:center}.panel{padding:18px}.question{font-size:19px}.legend{margin:12px 0 0}.bar i{min-width:1px}
button{cursor:pointer;font:inherit}button:focus-visible{outline:3px solid #d97706;outline-offset:3px}
#run{margin-left:auto;background:#07675f;color:white;border:0;border-radius:8px;padding:10px 18px;font-weight:bold}
#status{color:#05675e;font-size:14px;font-weight:bold}.path{font-size:14px;line-height:1.65}.rel{font-size:13px;color:#43566c}
.method{padding:14px}.method:nth-child(2){border-color:#6dbfb7;background:#f3fbfa}.method:nth-child(2) h3{color:#08685b}
.node:last-child{background:#dcf5ed;border-color:#91cfc0;color:#005c4b}
@media(max-width:650px){.wrap{padding:14px}.stat{flex:1 1 130px;min-width:0}#run{margin:0}.qmeta,.footer{overflow-wrap:anywhere}th,td{padding:7px 3px;font-size:12px}.stats{gap:6px}.tabs{gap:6px}}
</style></head><body><div class='wrap'>
<div class='eyebrow'>人工智能 · 期末课程论文演示</div>
<h1>知识图谱多跳推理的混合路径搜索</h1>
<p class='lead'>比较三条搜索路径，观察启发式排序如何改变扩展成本。</p>
<div class='stats'><div class='stat'><b>199 / 621</b><span>实体 / 三元组</span></div><div class='stat'><b>90</b><span>2—4 跳结构化问题</span></div><div class='stat'><b>4.1</b><span>GA-A* 测试集平均扩展</span></div><div class='stat'><b>100%</b><span>BFS / 手工 A* / GA-A* 测试准确率</span></div></div>
<div class='tabs' id='tabs'></div><div class='panel' aria-live='polite' id='panel'></div>
<div class='note'>单题使用固定种子 99，汇总表采用主实验设置。LLM 标签均指离线 Mock 模拟评分，未调用真实模型。教学图谱仅用于算法比较。</div>
<h2>测试集主结果（17 题）</h2><table id='summary'><thead><tr><th>方法</th><th>准确率 / %</th><th>平均扩展节点</th><th>冗余率 / %</th></tr></thead><tbody></tbody></table>
<h2>方法边界</h2><p>GA-A* 的改进来自结构化锚点进度启发式；LLM 在本实验中是受控的离线 Mock 顾问，只给动作建议，不决定答案。噪声从 0% 增到 50% 时，A*_GA+LLM 的准确率从 100% 降到 23.5%。小样本校准未降低扩展，分类器 AUC 为 0.897。上述结论受 17 题测试集、模板化问题与单一教学图谱限制，不用于临床决策。</p>
<div class='footer'>复现：在 kg-multihop-search 根目录运行 <code>python -m src.experiment</code> 等 5 条命令。代码与数据：<a href='https://github.com/jade-individual/kg-path-search'>github.com/jade-individual/kg-path-search</a></div>
</div><script>const DATA=__DATA__;
const tabs=document.getElementById('tabs'), panel=document.getElementById('panel');
function esc(s){return String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');}
let current=0,version=0;
const run=document.createElement('button'),status=document.createElement('span');
run.id='run';status.id='status';status.setAttribute('role','status');
run.textContent='运行三种搜索';
function render(i,live=null){
 current=i;version++;run.disabled=false;
 status.textContent=live?'已实时计算 · '+live.ms+' ms':'已载入样例 · 预计算';
 document.querySelectorAll('.tab').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
const s=DATA.samples[i]; document.querySelectorAll('.tab').forEach((b,j)=>b.classList.toggle('active',i===j));
 const m=live?live.methods:s.methods; const max=Math.max(...Object.values(m).map(x=>x.expanded),1);
 let cards=''; for(const name of ['BFS','A*_GA','MCTS']){const d=m[name]; if(!d) continue; let p=''; for(let k=0;k<d.path.length;k++){if(k) p+=' <span class="rel">—'+esc(d.relations[k-1]||'')+'→</span> '; p+='<span class="node">'+esc(d.path[k])+'</span>';} cards += `<div class="method"><h3>${name==='A*_GA'?'GA-A*':name}</h3><div class="metric">扩展 ${d.expanded} 个节点</div><div class="bar"><i style="width:${d.expanded/max*100}%"></i></div><div class="path">${p}</div></div>`;}
 panel.innerHTML=`<div class="qmeta">${s.pattern} · ${s.hops} 跳 · ${s.qid}</div><div class="question">${esc(s.question)}</div><div class="gold">可接受答案：<b>${s.gold.map(esc).join('、')}</b></div><div class="methods">${cards}</div><div class="legend">同一问题下三种搜索的扩展节点对比；蓝条越长，扩展越多。不同搜索口径与全测试集统计见论文第 5.2 节。</div>`; }
DATA.samples.forEach((s,i)=>{const b=document.createElement('button'); b.className='tab'; b.textContent='样例 '+(i+1)+' · '+s.pattern; b.onclick=()=>render(i); tabs.appendChild(b);});
tabs.append(status,run);render(0);
run.onclick=async()=>{
 const id=++version;run.disabled=true;status.textContent='正在执行 Python 搜索…';
 try{
 if(location.protocol==='file:')throw Error();
 const res=await fetch('/run/'+current,{cache:'no-store',signal:AbortSignal.timeout(10000)});
 if(!res.ok)throw Error();
 const data=await res.json();if(id===version)render(current,data);
 }catch(e){if(id===version){run.disabled=false;status.textContent='请运行 python -m src.demo 并打开 http://127.0.0.1:8765/';}}
};

const tb=document.querySelector('#summary tbody'); for(const [k,v] of Object.entries(DATA.summary)){const tr=document.createElement('tr'); tr.innerHTML=`<td>${k}</td><td class="${v.accuracy===100?'good':''}">${v.accuracy}</td><td>${v.expanded}</td><td>${v.redundant}</td></tr>`; tb.appendChild(tr);}
</script></body></html>'''
html_text=html_text.replace('__DATA__',payload)
(ROOT/'demo.html').write_text(html_text,encoding='utf-8')
print('wrote',ROOT/'demo.html','samples',len(samples),'bytes',len(html_text.encode('utf-8')))