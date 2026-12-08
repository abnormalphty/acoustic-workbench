import { formatNumber } from './forms.js';

const $ = selector => document.querySelector(selector);
const SERIES = ['#166bc1','#de6d30','#1c967e','#895bc4','#ab8517','#3d939f','#c03b70'];
const METRICS = {
  pa:{title:'声压幅值（Pa）', raw:'Pa'},
  spl:{title:'声压级（dB SPL）', raw:'dB SPL'},
  phase:{title:'相位（°）', raw:'°'},
  transfer:{title:'管 / 房传递幅值（dB）', raw:'dB'},
  'transfer-phase':{title:'管 / 房传递相位（°）', raw:'°'},
};
function valueFor(signal,metric,reference) {
  if (!signal || !signal.every(Number.isFinite)) return null;
  const [re,im] = signal, amplitude = Math.hypot(re,im);
  if (metric === 'pa') return amplitude;
  if (metric === 'phase') return Math.atan2(im,re)*180/Math.PI;
  if (metric.startsWith('transfer')) {
    if (!reference || !reference.every(Number.isFinite)) return null;
    const denominator = Math.hypot(...reference);
    if (denominator < 1e-16) return null;
    if (metric === 'transfer-phase') {
      const phase = Math.atan2(im,re)-Math.atan2(reference[1],reference[0]);
      return Math.atan2(Math.sin(phase),Math.cos(phase))*180/Math.PI;
    }
    return 20*Math.log10(Math.max(1e-16,amplitude/denominator));
  }
  return 20*Math.log10(Math.max(1e-16,amplitude/2e-5));
}
const trace = (name,x,y,color,customdata,style={}) => ({
  type:'scatter', mode:'lines+markers', name, x, y, customdata, connectgaps:false,
  marker:{size:x.length>100?3:5,...style.marker,color}, line:{width:2,...style.line,color},
  hovertemplate:'%{x:.4g}　%{y:.5g}<extra>%{fullData.name}</extra>',
});
function markerRows(modes, xRange, yMaximum, enabled) {
  const lines = [], traces = [];
  const groups = [
    [enabled.room ? modes?.room : [],'房间模态','#6e8399','dot'],
    [enabled.tube ? modes?.tube?.filter(mode=>mode.model!=='corrected') : [],'管模态 · 一维','#326da8','dash'],
    [enabled.tube ? modes?.tube?.filter(mode=>mode.model==='corrected') : [],'管模态 · 端修正','#ae7031','dashdot'],
  ];
  for (const [modesInGroup,name,color,dash] of groups) {
    const groupedByFrequency = new Map();
    for (const mode of modesInGroup ?? []) {
      const f = Number(mode.frequency);
      if (f < xRange[0] || f > xRange[1] || !Number.isFinite(f)) continue;
      const key = f.toFixed(4);
      if (!groupedByFrequency.has(key)) groupedByFrequency.set(key,{frequency:f,labels:[]});
      groupedByFrequency.get(key).labels.push(mode.label || name);
    }
    const shown = [...groupedByFrequency.values()];
    if (!shown.length) continue;
    for (const mode of shown) {
      lines.push({type:'line',xref:'x',yref:'paper',x0:mode.frequency,x1:mode.frequency,y0:0,y1:1,
        line:{color,width:1,dash},opacity:.47,layer:'below'});
    }
    traces.push({
      x:shown.map(row=>row.frequency), y:shown.map(()=>yMaximum), text:shown.map(row=>row.labels.join('<br>')),
      type:'scatter',mode:'markers',name,marker:{size:7,color,symbol:'triangle-down'},
      hovertemplate:'%{text}<br>%{x:.3f} Hz<extra>%{fullData.name}</extra>',showlegend:false,
    });
  }
  return {traces,lines};
}
function limits(values, fallback, fraction=.12) {
  let min = Infinity, max = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    min = Math.min(min,v);
    max = Math.max(max,v);
  }
  if (min === Infinity) return fallback;
  if (max === min) return [min-1,max+1];
  return [min-(max-min)*fraction,max+(max-min)*fraction];
}
const BASE = {
  margin:{t:13,r:15,b:41,l:58}, paper_bgcolor:'#fff',plot_bgcolor:'#fff',hovermode:'closest',
  font:{size:10,color:'#4d6981'},
  legend:{orientation:'h', y:1.02,x:0,xanchor:'left',yanchor:'bottom',font:{size:10}},
};
function grid(title,range) {
  return {title:{text:title,font:{size:11},standoff:6},range,automargin:true,gridcolor:'#e5edf5',
    linecolor:'#b5c9dc',linewidth:1,showline:true,zeroline:false,tickcolor:'#a7bcce',ticks:'outside',ticklen:3};
}

export class Charts {
  constructor(onFrequency) {
    this.onFrequency = onFrequency;
    this.plot = $('#plot');
    this.resize = new ResizeObserver(()=> {
      if (globalThis.Plotly && this.plot.data && this.plot.clientWidth && this.plot.clientHeight && !this.plot.hidden) {
        globalThis.Plotly.Plots.resize(this.plot).catch(()=>{});
      }
    });
    this.resize.observe(this.plot);
  }
  async draw({tab,metric,result,field,studies,modes}) {
    const empty = $('#chart-empty'), table = $('#results-table');
    this.plot.hidden = tab === 'table';
    table.hidden = tab !== 'table';
    if (tab === 'table') {
      empty.hidden = true;
      this.drawTable(result?.table,result?.errors);
      return;
    }
    let traces = [], shapes = [];
    let xTitle, yTitle, xRange, yRange;
    const quantity = metric.startsWith('transfer') && tab === 'axis' ? 'spl' : metric;
    xTitle = tab === 'axis' ? '距谐振管起点（m）' : '频率（Hz）';
    yTitle = METRICS[quantity].title;
    if (tab === 'axis') {
      const axis = field?.axis;
      const x = axis?.distance ?? [];
      const y = (axis?.pressure ?? []).map(signal=>valueFor(signal,quantity));
      if (x.length && y.some(Number.isFinite)) traces = [trace('轴线复声压',x,y,SERIES[0])];
      xRange = limits(x,[-.1,.9],.02);
    } else {
      const curves = result?.curves ?? [];
      curves.forEach((curve,index) => {
        const rows = curve.points ?? [];
        if (!rows.length) return;
        const x = rows.map(row=>row.frequency);
        const data = rows.map(row=>({frequency:row.frequency,curve:index}));
        const color = SERIES[index%SERIES.length];
        const cols = Math.max(...rows.map(row=>row.references?.length ?? 0),0);
        if (quantity.startsWith('transfer')) {
          for (let ref = 0; ref < cols; ref++) {
            const y = rows.map(row=>valueFor(row.mic, quantity,row.references?.[ref]));
            traces.push(trace(`${curve.name} / 探针 ${ref+1}`,x,y,SERIES[(index+ref)%SERIES.length],data));
          }
        } else {
          traces.push(trace(curves.length === 1 ? '麦克风' : curve.name,x,rows.map(row=>valueFor(row.mic,quantity)),color,data));
          if (curves.length === 1) {
            for (let ref = 0; ref < cols; ref++) {
              const y = rows.map(row=>valueFor(row.references?.[ref],quantity));
              traces.push(trace(`房间探针 ${ref+1}`,x,y,SERIES[ref+1],data,{line:{dash:'dot'}}));
            }
          }
        }
      });
      xRange = studies ? [studies.start,studies.stop] : [100,500];
      if (traces.length) xRange = limits(traces.flatMap(series=>series.x),xRange,.025);
    }
    yRange = quantity.endsWith('phase') ? [-185,185] : limits(traces.flatMap(series=>series.y),quantity==='pa'?[0,1]:[0,80]);
    const hasData = traces.some(series=>series.y.some(Number.isFinite));
    if (tab === 'frf') {
      const overlays = markerRows(result?.modes ?? modes,xRange,yRange[1]-(yRange[1]-yRange[0])*.055,{
        room:$('#room-modes').checked,tube:$('#tube-modes').checked,
      });
      traces.push(...overlays.traces);
      shapes = overlays.lines;
    }
    empty.hidden = hasData;
    empty.textContent = tab==='axis'?'单频计算后显示管轴声压':
      quantity.startsWith('transfer')&&result?'暂无可用的参考探针数据':'扫频计算后显示频率响应';
    if (!globalThis.Plotly) {
      empty.hidden = false;
      empty.textContent = 'Plotly 加载失败。';
      return;
    }
    const showLegend = hasData && traces.filter(series=>series.showlegend!==false).length>1;
    const size = this.plot.getBoundingClientRect();
    await globalThis.Plotly.react(this.plot,traces,{
      ...BASE, margin:{...BASE.margin,t:showLegend?31:14},
      width:Math.max(260,size.width),height:Math.max(140,size.height),
      xaxis:grid(xTitle,xRange),yaxis:grid(yTitle,yRange),shapes,showlegend:showLegend, dragmode:'zoom',
    },{responsive:true,displaylogo:false,scrollZoom:true,modeBarButtonsToRemove:['select2d','lasso2d']});
    this.plot.removeAllListeners?.('plotly_click');
    this.plot.on('plotly_click',event=>{
      const source = event.points?.find(point=>Number.isFinite(point.customdata?.frequency))?.customdata;
      if (source) this.onFrequency(source);
    });
  }
  drawTable(rows, errors) {
    const tableRoot = $('#results-table');
    tableRoot.replaceChildren();
    if (errors?.length) {
      const details = document.createElement('details');
      details.className = 'case-errors';
      const summary = document.createElement('summary');
      summary.textContent = `${errors.length} 个参数工况未能计算`;
      details.append(summary);
      for (const problem of errors) {
        const row = document.createElement('p');
        row.textContent = `${problem.name} · ${problem.error}`;
        details.append(row);
      }
      tableRoot.append(details);
    }
    if (!rows?.length) {
      const note = document.createElement('p');
      note.className = 'table-empty';
      note.textContent = '运行耦合对照或参数扫描以查看定量结果。';
      tableRoot.append(note);
      return;
    }
    const columns = [
      ['name','工况'],['frequency','峰位（Hz）'],['amplitude','峰值（Pa）'],['q','Q'],
      ['delta_frequency','Δf（Hz）'],['delta_db','峰值变化（dB）'],['error_rms_db','RMS 差（dB）'],
    ];
    const table = document.createElement('table');
    table.createCaption().textContent = `基准工况 · ${rows[0].name}`;
    const head = table.createTHead().insertRow();
    for (const [_,name] of columns) {
      const th = document.createElement('th');
      th.scope='col';
      th.textContent=name;
      head.append(th);
    }
    const body = table.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const [key] of columns) {
        const cell = tr.insertCell();
        const value = row[key];
        cell.textContent= typeof value === 'number' ? formatNumber(value) : value ?? '—';
      }
    }
    tableRoot.append(table);
    const additional = rows.filter(row=>row.peaks?.length > 1);
    if (additional.length) {
      const details = document.createElement('details');
      details.className = 'case-peaks';
      const summary = document.createElement('summary');
      summary.textContent = '查看多峰工况';
      details.append(summary);
      for (const row of additional) {
        const label = document.createElement('p');
        const data = row.peaks.map(peak=>`${formatNumber(peak.frequency)} Hz · ${formatNumber(peak.amplitude)} Pa · Q ${formatNumber(peak.q)}`);
        label.textContent = `${row.name} ─ ${data.join(' / ')}`;
        details.append(label);
      }
      tableRoot.append(details);
    }
  }
}
