import { DEFAULT_DISPLAY, PALETTES, UNITS, Viewport } from './viewport.js';
import { displayRangeValue, formatNumber, panelMarkup, PANELS, PRESETS, writePath } from './forms.js';
import { Charts } from './charts.js';

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const clone = value => structuredClone(value);
const state = {
  config:null, preview:null, previewTicket:0, previewTimer:0, geometry:null, mesh:null, field:null,
  meshJob:null, fieldJob:null, csvJob:null, active:null, busy:false,
  result:null, panel:'tube', mode:'geometry', chart:'frf', metric:'spl',
  display:{...DEFAULT_DISPLAY}, uniformWall:{kind:'rigid',z_re:413,z_im:0,alpha:.99},
};
const MODES = {geometry:'几何预览',mesh:'四面体网格',field:'复声压场',charts:'曲线分析'};
const JOBS = {mesh:'生成网格',field:'计算单频声场',sweep:'扫频计算',compare:'耦合对照',sensitivity:'参数敏感度扫描'};
const POST = data => ({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
let viewport;

try {
  viewport = new Viewport($('#viewport'),$('#axes-badge'),phase => {
    state.display.phase = phase;
    const slider = $('#control-phase');
    if (slider) slider.value = phase;
    const label = $('[data-range-value="phase"]');
    if (label) label.value=displayRangeValue('phase',phase);
  });
} catch (error) {
  const helper = $('#scene-empty');
  helper.textContent = 'WebGL 初始化失败。三维视口需要启用硬件加速。';
  helper.hidden = false;
  console.error(error);
}
const charts = new Charts(({frequency,curve}) => {
  const resultCurve = state.result?.curves?.[curve];
  runJob('field',{config:resultCurve?.config ?? state.config,frequency});
});
let noticeTimer = 0;
let chartTask = null;
let renderTask = 0;

function showNotice(message) {
  const notice = $('#notice');
  notice.textContent = message;
  notice.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(()=>notice.hidden=true,6500);
}
function describeError(payload,status) {
  const entry = payload?.detail ?? payload?.error ?? payload?.message;
  if (Array.isArray(entry)) return entry.map(error=>`${error.loc?.slice(1).join('.') ?? ''} ${error.msg ?? error}`).join(' · ');
  return typeof entry === 'string' ? entry : `请求失败（HTTP ${status}）`;
}
async function request(path,init,format = 'json') {
  const response = await fetch(path,init);
  if (!response.ok) {
    const details = await response.json().catch(()=>null);
    throw new Error(describeError(details,response.status));
  }
  return response[format]();
}
function renderPanel() {
  $('#panel-title').textContent = PANELS[state.panel][0];
  $('#panel-subtitle').textContent = PANELS[state.panel][1];
  $('#panel-content').innerHTML = panelMarkup(state.panel,state.config,state.display,{
    range:viewport?.getRange() ?? [0,80], air:state.preview?.air ?? null,
    uniformWall:state.uniformWall,hasCsv:!!(state.csvJob || state.fieldJob),
    hasField:!!state.fieldJob,hasVtu:!!(state.fieldJob || state.meshJob),mode:state.mode,
  });
  $$('#model-tree button[data-panel]').forEach(button=>button.classList.toggle('active',button.dataset.panel===state.panel));
  $('#show-display').hidden = state.mode !== 'field' || state.panel === 'display';
  updateButtons();
}
function setPanel(panel) {
  state.panel = panel;
  const node = $$('[data-panel]').find(button=>button.dataset.panel===panel);
  if (node) node.closest('details').open = true;
  renderPanel();
}
function updateButtons() {
  $$('.needs-config').forEach(button=>button.disabled=!state.config || state.busy);
  $('#export-csv').disabled = !(state.csvJob || state.fieldJob);
}
function previewSoon(delay = 210) {
  clearTimeout(state.previewTimer);
  state.previewTicket++;
  const ticket = state.previewTicket;
  state.previewTimer = setTimeout(()=>refreshPreview(ticket),delay);
}
async function refreshPreview(ticket) {
  if (!state.config) return;
  $('#panel-status').textContent = '正在更新模型';
  try {
    const preview = await request('/api/preview',POST({config:state.config}));
    if (ticket !== state.previewTicket) return;
    state.preview = preview;
    state.geometry = preview.geometry;
    updateEstimate(preview.estimate);
    if (state.mode === 'geometry' || state.mode === 'mesh' && !state.mesh || state.mode === 'field' && !state.field) refreshViewport();
    $('#panel-status').textContent = '模型有效';
    const status = $('#status-study');
    status.classList.remove('status-error');
    status.textContent = '三维频域 · Helmholtz 方程';
    status.removeAttribute('title');
    if (state.panel === 'air' && !$('#panel-content').contains(document.activeElement)) renderPanel();
    if (!state.result && state.chart === 'frf') drawCharts();
  } catch (error) {
    if (ticket !== state.previewTicket) return;
    $('#panel-status').textContent = '参数需要检查';
    $('#status-study').classList.add('status-error');
    $('#status-study').textContent = error.message;
    $('#status-study').title = error.message;
    updateEstimate();
  }
}
function updateEstimate(estimate) {
  $('#estimate-preset').textContent = PRESETS[state.config.mesh.preset] ?? '—';
  $('#estimate-dof').textContent = Number.isFinite(estimate?.dof) ? `≈ ${Math.round(estimate.dof).toLocaleString('zh-CN')} DOF` : '—';
  const format = number=>Number.isFinite(number) ? Math.round(number).toLocaleString('zh-CN') : '—';
  $('#estimate-detail').textContent = estimate ?
    `约 ${format(estimate.tetrahedra)} 个四面体 · ${formatNumber(estimate.per_wavelength)} 单元 / 波长` : '参数有效后自动估算';
}
function setTask(status,text,progress=0) {
  $('#taskbar').dataset.state = status;
  $('#task-message').textContent = text;
  const pending = status === 'queued' || status === 'running';
  $('#task-progress').hidden = !pending;
  $('#task-progress').value = Math.min(1,Math.max(0,progress));
  $('#cancel').hidden = !pending;
  $('#cancel').disabled = !state.active || state.active.cancel;
}
function updateLegend() {
  const legend = $('#legend');
  legend.hidden = state.mode !== 'field' || !state.field || !viewport;
  if (legend.hidden) return;
  const [min,max] = viewport.getRange();
  $('#legend-title').textContent=UNITS[state.display.quantity];
  $('#legend-bar').style.background=`linear-gradient(to top,${PALETTES[state.display.palette].join(',')})`;
  $('#legend-ticks').replaceChildren(...[max,(max+min)/2,min].map(value=>{
    const label = document.createElement('span');
    label.textContent=formatNumber(value);
    return label;
  }));
}
function syncDisplay() {
  viewport?.setDisplay(state.display);
  updateLegend();
}
function refreshViewport() {
  viewport?.setMode(state.mode);
  if (state.mode === 'geometry') {
    if (state.geometry) viewport?.setGeometry(state.geometry);
  }
  if (state.mode === 'mesh' && state.mesh) {
    viewport?.setGeometry(state.mesh.geometry);
    viewport?.setField(null);
    viewport?.setMesh(state.mesh.data);
  }
  if (state.mode === 'field' && state.field) {
    viewport?.setGeometry(state.field.geometry);
    if (viewport?.mesh !== state.field.mesh) viewport?.setField(null);
    viewport?.setMesh(state.field.mesh);
    viewport?.setField(state.field.data);
  }
  if ((state.mode === 'mesh' && !state.mesh || state.mode === 'field' && !state.field) && state.geometry) viewport?.setGeometry(state.geometry);
  syncDisplay();
  if (!viewport) return;
  const helper = $('#scene-empty');
  const tip = state.mode === 'mesh' && !state.mesh ? '生成网格后查看四面体与剖切' :
    state.mode === 'field' && !state.field ? '计算单频声场后查看三维切面和等值面' : '';
  helper.hidden = !tip;
  helper.textContent = tip;
  if (state.mode === 'field' && state.field) $('#scene-metric').textContent = `${formatNumber(state.field.data.frequency)} Hz`;
  else if (state.mode === 'mesh' && state.mesh) {
    const info = state.mesh.data.info;
    $('#scene-metric').textContent=`${(info?.tetrahedra ?? state.mesh.data.tets.length).toLocaleString('zh-CN')} 个四面体 · ${(info?.dof ?? state.mesh.data.points.length).toLocaleString('zh-CN')} DOF`;
  } else $('#scene-metric').textContent = state.geometry ? `${state.geometry.room.size.map(formatNumber).join(' × ')} m` : '';
}
function setMode(mode,openPanel=true) {
  state.mode = mode;
  $$('[data-mode]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.mode===mode)));
  $('#view-context').textContent = MODES[mode];
  $('#view-title').textContent = mode==='charts' ? '研究结果' : '三维模型';
  $('.mainstage').classList.toggle('charts-only',mode==='charts');
  $('#scene-wrap').hidden = mode==='charts';
  $('#geometry-key').hidden = mode!=='geometry';
  if (openPanel && mode==='field') setPanel('display');
  if (openPanel && mode==='mesh') setPanel('mesh-display');
  if (openPanel && mode==='geometry' && ['mesh-display','display'].includes(state.panel)) setPanel('tube');
  refreshViewport();
  renderPanel();
  drawCharts();
}
function setChart(chart) {
  state.chart=chart;
  $$('[data-chart]').forEach(button=>button.classList.toggle('active',button.dataset.chart===chart));
  $('#chart-metric-label').hidden = chart==='table';
  $$('#chart-metric option[value^="transfer"]').forEach(option=>option.disabled=chart==='axis');
  if (chart==='axis' && state.metric.startsWith('transfer')) {
    state.metric='spl';
    $('#chart-metric').value='spl';
  }
  $('.chart-footer').hidden = chart!=='frf';
  drawCharts();
}
function drawCharts() {
  if (chartTask) cancelAnimationFrame(chartTask);
  chartTask = requestAnimationFrame(()=>charts.draw({
    tab:state.chart,metric:state.metric,result:state.result,field:state.field?.data,
    modes:state.preview?.modes,studies:state.config?.study,
  }).catch(error=>console.error(error)));
}
const pause = milliseconds => new Promise(resolve=>setTimeout(resolve,milliseconds));
async function runJob(kind, overrides={}) {
  if (state.busy || !state.config) return;
  state.busy = true;
  updateButtons();
  setTask('queued',`${JOBS[kind]} · 正在提交`);
  try {
    const config = clone(overrides.config ?? state.config);
    const job = await request('/api/jobs',POST({kind,config,...(overrides.frequency!==undefined?{frequency:overrides.frequency}:{})}));
    const id=job.id;
    state.active={id,cancel:false};
    let failures = 0;
    while (state.active?.id === id) {
      let current;
      try {
        current = await request(`/api/jobs/${id}`);
        failures=0;
      } catch (error) {
        if (++failures>=4) throw error;
        await pause(700);
        continue;
      }
      const fraction = current.progress ?? 0;
      const text = current.message || JOBS[kind];
      setTask(current.status,current.status==='running'?`${text} · ${Math.floor(100*fraction)}%`:text,fraction);
      if (current.status==='completed') {
        await loadResult(id,kind,current.result);
        break;
      }
      if (current.status==='failed') throw new Error(describeError(current,500));
      if (current.status==='cancelled') {
        setTask('cancelled',`${JOBS[kind]}已取消`);
        break;
      }
      await pause(410);
    }
  } catch (error) {
    setTask('failed',`${JOBS[kind]}失败 · ${error.message}`);
    showNotice(error.message);
  } finally {
    state.busy=false;
    state.active=null;
    updateButtons();
  }
}
async function loadResult(id,kind,result) {
  if (kind==='mesh' || kind==='field') {
    setTask('running','正在加载三维网格',1);
    const mesh = await request(`/api/jobs/${id}/mesh`);
    const geometry = result?.geometry ?? state.geometry;
    state.meshJob=id;
    state.mesh={data:mesh,geometry};
    if (kind==='field') {
      setTask('running','正在加载复声压场',1);
      const field = await request(`/api/jobs/${id}/field`);
      state.fieldJob=id;
      state.field={data:field,geometry,mesh};
      setMode('field');
      setChart(state.result ? 'frf' : 'axis');
      setTask('completed',`${formatNumber(field.frequency)} Hz 声场已计算`);
    } else {
      setMode('mesh');
      setTask('completed',`网格已生成 · ${mesh.tets.length.toLocaleString('zh-CN')} 个四面体`);
    }
  } else {
    state.result = result;
    state.csvJob = id;
    setChart(result.errors?.length ? 'table' : 'frf');
    const failed = result.errors?.length ? ` · ${result.errors.length} 个工况未计算` : '';
    setTask('completed',`${JOBS[kind]}完成 · ${result.curves.length} 条曲线${failed}`);
    if (kind!=='sweep') setMode('charts',false);
  }
  updateButtons();
  if (state.panel==='exports') renderPanel();
}
async function cancelJob() {
  if (!state.active || state.active.cancel) return;
  const job = state.active;
  job.cancel=true;
  $('#cancel').disabled = true;
  try {
    await request(`/api/jobs/${job.id}/cancel`,{method:'POST'});
  } catch (error) {
    job.cancel=false;
    $('#cancel').disabled=false;
    showNotice(error.message);
  }
}
function downloadUrl(url,name) {
  const anchor=document.createElement('a');
  anchor.href=url;
  anchor.download=name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
}
async function download(path,name,init) {
  try {
    const blob = await request(path,init,'blob');
    const url=URL.createObjectURL(blob);
    downloadUrl(url,name);
    setTimeout(()=>URL.revokeObjectURL(url),4000);
  } catch (error) {
    showNotice(error.message);
  }
}
function exportCsv() {
  const id = state.csvJob ?? state.fieldJob;
  if (id) download(`/api/jobs/${id}/csv`,state.csvJob?'acoustics-sweep.csv':'acoustics-pressure.csv');
}
async function importConfig(input) {
  const file = input.files?.[0];
  if (!file) return;
  try {
    const cfg = await request('/api/yaml/import',{method:'POST',headers:{'Content-Type':'text/plain; charset=utf-8'},body:await file.text()});
    state.config=cfg.config ?? cfg;
    renderPanel();
    setMode('geometry');
    setTask('completed',`已导入 ${file.name}`);
    previewSoon(0);
  } catch (error) {
    showNotice(error.message);
  } finally { input.value=''; }
}
function actions(name) {
  switch (name) {
  case 'open-walls': setPanel('walls'); break;
  case 'open-tube-boundary': setPanel('tube-boundary'); break;
  case 'open-mic-boundary': setPanel('mic-boundary'); break;
  case 'mesh-display': setMode('mesh'); break;
  case 'add-reference':
    if (state.config.references.length<2) {
      state.config.references.push(state.config.room.size.map((d,i)=>Math.round(d*[.78,.77,.44][i]*100)/100));
      renderPanel(); previewSoon();
    }
    break;
  case 'apply-walls':
    for (const face of Object.keys(state.config.room.walls)) state.config.room.walls[face]=clone(state.uniformWall);
    renderPanel(); previewSoon();
    break;
  case 'toggle-animation':
    if (!state.field) { showNotice('请先计算单频声场。'); break; }
    if (!state.display.playing) state.display.quantity='real';
    state.display.playing=!state.display.playing;
    if (state.mode!=='field') setMode('field');
    syncDisplay(); renderPanel();
    break;
  case 'export-csv': exportCsv(); break;
  case 'export-vtu': {
    const id = state.fieldJob ?? state.meshJob;
    if (id) download(`/api/jobs/${id}/vtu`,state.fieldJob?'acoustics-field.vtu':'acoustics-mesh.vtu');
    break;
  }
  case 'export-screenshot': {
    const image=viewport?.screenshot();
    if (image) downloadUrl(image,'acoustics-viewport.png');
    break;
  }
  default:
    if (name.startsWith('remove-reference-')) {
      state.config.references.splice(Number(name.at(-1)),1);
      renderPanel(); previewSoon();
    }
  }
}
function changeControl(input,event) {
  const kind = input.dataset.type;
  const path = input.dataset.path;
  if (!path || !kind || !state.config) return;
  if (input.tagName === 'SELECT' || input.type === 'checkbox') {
    if (event !== 'change') return;
  }
  if (kind === 'list') {
    if (event !== 'change') return;
    const values=input.value.trim().split(/[，,\s]+/).filter(Boolean).map(Number);
    if (!values.length || values.some(value=>!Number.isFinite(value))) {
      showNotice('请输入以逗号分隔的有限数值。');
      return;
    }
    writePath(state.config,path,values);
    previewSoon();
    return;
  }
  if (!input.checkValidity()) return;
  let value = input.value;
  if (input.type === 'checkbox') value=input.checked;
  else if (input.type === 'number' || input.type === 'range' || kind === 'integer') {
    if (!input.value && !['display-number','optional'].includes(kind)) return;
    value=input.value ? Number(input.value) : null;
    if (value !== null && !Number.isFinite(value)) return;
    if (path==='study.count' && !Number.isInteger(value)) return;
  }
  const render = input.dataset.rerender === 'true';
  if (kind === 'uniform') {
    writePath(state.uniformWall,path.slice(5),value);
    if (render) renderPanel();
    return;
  }
  if (kind === 'display' || kind === 'display-number') {
    if (path==='minimum' && value!==null && state.display.maximum!==null && value>=state.display.maximum ||
        path==='maximum' && value!==null && state.display.minimum!==null && value<=state.display.minimum) {
      if (event==='change') showNotice('色标上限需大于下限。');
      return;
    }
    writePath(state.display,path,value);
    if (path==='quantity') {
      state.display.minimum=null;
      state.display.maximum=null;
      state.display.threshold=null;
    }
    if (path==='phase' && state.display.playing) {
      state.display.playing=false;
      const playButton = $('[data-action="toggle-animation"]');
      if (playButton) playButton.textContent='播放';
    }
    if (input.type==='range') {
      const label = $(`[data-range-value="${path}"]`);
      if (label) label.value=displayRangeValue(path,value);
      const onSwitch = {xPosition:'x',yPosition:'y',zPosition:'z',tubeCrossPosition:'tubeCross',clipPosition:'clip'}[path];
      if (onSwitch && !state.display[onSwitch]) {
        state.display[onSwitch]=true;
        const toggle = $(`#control-${onSwitch}`);
        if (toggle) toggle.checked=true;
      }
    }
    cancelAnimationFrame(renderTask);
    if (render) {syncDisplay();renderPanel();}
    else renderTask=requestAnimationFrame(syncDisplay);
    return;
  }
  if (kind==='optional' && value===null) delete state.config.mesh[path.split('.').at(-1)];
  else writePath(state.config,path,value);
  if (render) renderPanel();
  previewSoon();
}

document.addEventListener('click',event=>{
  const button=event.target.closest('button');
  if (!button || button.disabled) return;
  const {camera,mode,panel,chart,job,action}=button.dataset;
  if (camera) {
    viewport?.setCamera(camera);
    $$('[data-camera]').forEach(entry=>entry.classList.toggle('active',entry.dataset.camera===camera));
  }
  if (mode) setMode(mode);
  if (panel) setPanel(panel);
  if (chart) setChart(chart);
  if (job) runJob(job);
  if (action) actions(action);
});
$('#chart-metric').addEventListener('change',event=>{state.metric=event.target.value;drawCharts();});
for (const id of ['room-modes','tube-modes']) $(`#${id}`).addEventListener('change',drawCharts);
$('#panel-content').addEventListener('input',event=>changeControl(event.target,'input'));
$('#panel-content').addEventListener('change',event=>changeControl(event.target,'change'));
$('#cancel').addEventListener('click',cancelJob);
$('#show-display').addEventListener('click',()=>setPanel('display'));
$('#export-csv').addEventListener('click',exportCsv);
$('#yaml-import').addEventListener('click',()=>$('#yaml-file').click());
$('#yaml-file').addEventListener('change',event=>importConfig(event.target));
$('#yaml-export').addEventListener('click',()=>{
  if (state.config) download('/api/yaml/export','acoustic-model.yaml',POST({config:state.config}));
});

async function boot() {
  updateButtons();
  try {
    const config = await request('/api/config');
    state.config = config.config ?? config;
    $('#connection').classList.add('online');
    $('#connection').replaceChildren(document.createElement('i'),document.createTextNode('本地求解器已连接'));
    renderPanel();
    setTask('idle','就绪 · 可生成网格或开始求解');
    drawCharts();
    previewSoon(0);
  } catch (error) {
    setTask('failed',`连接求解器失败 · ${error.message}`);
    showNotice(error.message);
  }
}
boot();
