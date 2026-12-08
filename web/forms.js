import { PALETTES, UNITS } from './viewport.js';

export const PANELS = {
  room:['矩形房间','几何设置'], tube:['圆柱谐振管','几何设置'], speaker:['扬声器','几何与激励'],
  mic:['麦克风','几何与测量'], references:['参考探针','房间声压参考'], air:['空气参数','物性与损耗'],
  walls:['房间六面','边界条件'], 'tube-boundary':['管端与管壁','边界条件'],
  'mic-boundary':['感声面','边界条件'], mesh:['网格与求解器','离散设置'],
  study:['频域与扫频','频率采样'], compare:['耦合对照','三工况扫频'],
  sensitivity:['参数敏感度','单参数扫描'], display:['三维声场显示','后处理'],
  'mesh-display':['网格剖切','后处理'], exports:['导出结果','后处理'],
};
const WALLS = {left:'左壁 · X = 0',right:'右壁 · X = Lx',front:'前壁 · Y = 0',back:'后壁 · Y = Ly',bottom:'底面 · Z = 0',top:'顶面 · Z = Lz'};
const BOUNDARIES = {rigid:'刚性',impedance:'复声阻抗',absorption:'法向吸声系数'};
export const PRESETS = {preview:'快速预览',standard:'标准',fine:'高精度'};
const SWEEP_PARAMETERS = {
  'tube.x':'谐振管起点 X（m）','tube.y':'谐振管起点 Y（m）','tube.z':'谐振管起点 Z（m）',
  'room.absorption':'房间六壁吸声系数',
  'speaker.x':'扬声器振膜 X（m）','speaker.y':'扬声器振膜 Y（m）','speaker.z':'扬声器振膜 Z（m）',
  'speaker.yaw':'扬声器方位角（°）','speaker.pitch':'扬声器俯仰角（°）',
  'mic.x':'麦克风感声面 X（m）','mic.y':'麦克风感声面 Y（m）','mic.z':'麦克风感声面 Z（m）',
  'mic.radius':'麦克风半径（m）','mic.length':'麦克风长度（m）',
};

const escape = value => String(value ?? '').replace(/[&<>"']/g, token => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[token]));
const setValue = (path,value) => path.split('.').reduce((a,b) => a?.[b],value);
export function getPath(root,path) { return setValue(path,root); }
export function writePath(root,path,value) {
  const parts = path.split('.');
  const target = parts.slice(0,-1).reduce((a,b) => a[b],root);
  target[parts.at(-1)] = value;
}

function control(path,label,html,unit = '',wide = false) {
  return `<div class="form-row${wide?' wide':''}"><label for="control-${path}">${label}${unit ? ` <span class="unit">${unit}</span>` : ''}</label>${html}</div>`;
}
function number(root,path,label,unit='',limits={},type='config') {
  const {min,max,step='any'} = limits;
  const attrs = `${min != null ? `min="${min}"` : ''} ${max != null ? `max="${max}"` : ''} step="${step}"`;
  return control(path,label,`<input type="number" id="control-${path}" data-type="${type}" data-path="${path}" value="${escape(getPath(root,path))}" ${attrs}>`,unit);
}
function select(root,path,label,choices,type='config', rerender=true) {
  const value = String(getPath(root,path));
  const options = Object.entries(choices).map(([key, text]) => `<option value="${escape(key)}" ${key === value?'selected':''}>${escape(text)}</option>`).join('');
  return control(path,label,`<select id="control-${path}" data-type="${type}" data-path="${path}" data-rerender="${rerender}">${options}</select>`);
}
function checkbox(root,path,label,type='config',rerender=true) {
  return `<div class="form-row"><label for="control-${path}">${label}</label><input id="control-${path}" type="checkbox" data-type="${type}" data-path="${path}" data-rerender="${rerender}" ${getPath(root,path)?'checked':''}></div>`;
}
function range(root,path,label,min=0,max=1,step=.01,unit='') {
  const value = getPath(root,path);
  return control(path,label,`<div class="range-control"><input type="range" id="control-${path}" data-type="display" data-path="${path}" min="${min}" max="${max}" step="${step}" value="${escape(value)}"><output data-range-value="${path}">${displayRangeValue(path,value)}</output></div>`,unit);
}
export function displayRangeValue(path,value) {
  if (path === 'phase') return `${Math.round(value*180/Math.PI)}°`;
  if (path === 'speed') return value.toFixed(2);
  return `${Math.round(value*100)}%`;
}
function vector(cfg,path,title,labels=['X','Y','Z']) {
  return `<h3 class="form-heading">${title}</h3><div class="input-vector">${labels.map((name,i) => number(cfg,`${path}.${i}`,name,'m')).join('')}</div>`;
}
function text(label,path,value) {
  return control(path,label,`<input type="text" id="control-${path}" data-type="list" data-path="${path}" value="${escape(value)}" spellcheck="false">`,'',true);
}
function boundary(cfg,path,label,allowOpen=false,type='config') {
  const options = allowOpen ? {open:'开放连通', ...BOUNDARIES} : BOUNDARIES;
  const current = getPath(cfg,path)?.kind;
  return select(cfg,`${path}.kind`,label,options,type) + (
    current === 'impedance'
      ? number(cfg,`${path}.z_re`,'阻抗实部','Pa·s/m',{min:0},type)+number(cfg,`${path}.z_im`,'阻抗虚部','Pa·s/m',{},type)
      : current === 'absorption' ? number(cfg,`${path}.alpha`,'吸声系数','',{min:0,max:1},type) : '');
}
const section = (title,html) => `<fieldset class="form-section"><legend>${title}</legend>${html}</fieldset>`;
const note = html => `<p class="form-note">${html}</p>`;
const actions = (...buttons) => `<div class="form-actions">${buttons.join('')}</div>`;
const action = (name,label,cls='',disabled=false) => `<button data-action="${name}" class="${cls}" ${disabled?'disabled':''}>${label}</button>`;
const job = (kind,label) => `<button data-job="${kind}" class="primary needs-config">${label}</button>`;

export function panelMarkup(panel,cfg,display,ui) {
  if (!cfg) return note('正在读取模型配置。');
  const a = {min:0};
  const angle = {min:-360,max:360};
  const pitch = {min:-90,max:90};
  switch (panel) {
  case 'room':
    return section('房间尺寸',
      vector(cfg,'room.size','长 × 宽 × 高',['Lx','Ly','Lz']))+
      note('坐标原点在左前下角。六个壁面可在边界条件中分别设置。')+actions(action('open-walls','设置房间边界'));
  case 'tube':
    return section('管体',checkbox(cfg,'tube.enabled','启用谐振管')+
      number(cfg,'tube.radius','内半径 R','m',a)+number(cfg,'tube.length','管长 L','m',a)+number(cfg,'tube.thickness','壁厚 t','m',a))+
      section('位置与朝向',
        vector(cfg,'tube.start','起点坐标')+
        number(cfg,'tube.yaw','方位角','°',angle)+number(cfg,'tube.pitch','俯仰角','°',pitch))+
      note('方位角从 +X 向 +Y 增加，俯仰角向 +Z 增加。')+actions(action('open-tube-boundary','设置管端边界'));
  case 'speaker':
    return section('箱体与振膜',
      select(cfg,'speaker.body','箱体形状',{cylinder:'圆柱形',box:'长方体'})+
      number(cfg,'speaker.radius','振膜半径','m',a)+number(cfg,'speaker.depth','箱体深度','m',a)+
      (cfg.speaker.body==='box'?number(cfg,'speaker.width','箱体宽度','m',a)+number(cfg,'speaker.height','箱体高度','m',a):'')+
      number(cfg,'speaker.velocity','法向振速','m/s'))+
      section('位置与朝向',vector(cfg,'speaker.center','振膜中心')+
        checkbox(cfg,'speaker.auto_aim','自动对准管口')+
        (cfg.speaker.auto_aim ? select(cfg,'speaker.aim_end','目标管口',{start:'起点一端',end:'末端一端'}) :
          number(cfg,'speaker.yaw','方位角','°',angle)+number(cfg,'speaker.pitch','俯仰角','°',pitch)))+
      note('扬声器箱体沿振膜朝向的反方向延伸。');
  case 'mic':
    return section('测量模型',select(cfg,'mic.model','模型',{point:'理想点探针',disk:'虚拟圆盘平均',solid:'实体圆柱探头'})+
      (cfg.mic.model==='point'?'':number(cfg,'mic.radius','感声面半径','m',a))+
      (cfg.mic.model==='solid'?number(cfg,'mic.length','探头长度','m',a):''))+
      section('位置与朝向',
        (cfg.mic.model==='solid' ? select(cfg,'mic.mount','安装',{free:'自由放置',axial:'轴向伸入',radial:'侧壁径向插入'}) : '')+
        vector(cfg,'mic.position',cfg.mic.model==='point'?'探针坐标':'感声面中心')+
        (cfg.mic.model==='point'?'':number(cfg,'mic.yaw','方位角','°',angle)+number(cfg,'mic.pitch','俯仰角','°',pitch)))+
      (cfg.mic.model==='solid'?note('实体探头从流体域扣除。轴向或径向安装时，感声面位置用于确定安装位置。')+actions(action('open-mic-boundary','设置感声面边界')):
        note('虚拟感声面和理想点探针均不改变流体域。'));
  case 'references': {
    const count = cfg.references.length;
    return [...cfg.references.entries()].map(([i]) =>
      section(`房间探针 ${i+1}`,vector(cfg,`references.${i}`,'探针坐标')+actions(action(`remove-reference-${i}`,'移除探针')))).join('')+
      actions(action('add-reference','添加房间探针','',count>=2))+note('管 / 房传递函数使用房间探针的复声压作为分母。');
  }
  case 'air':
    return section('空气物性',select(cfg,'air.mode','指定方式',{temperature:'由温度计算',manual:'手动指定'})+
      (cfg.air.mode==='manual'?number(cfg,'air.c','声速 c','m/s',a)+number(cfg,'air.rho','密度 ρ','kg/m³',a):
        number(cfg,'air.temperature','温度','°C')+note(ui.air === null ? '' : `声速 ${escape(ui.air?.c?.toFixed(2))} m/s · 密度 ${escape(ui.air?.rho?.toFixed(3))} kg/m³`)))+
      section('传播衰减',number(cfg,'air.alpha0','常数项 α₀','m⁻¹',a)+number(cfg,'air.alpha1','平方根项 α₁','m⁻¹',a))+
      note('衰减模型采用 α₀ + α₁√(f / 1 kHz)。');
  case 'walls':
    return section('统一设置',boundary({wall:ui.uniformWall},'wall','边界类型',false,'uniform')+actions(action('apply-walls','应用到六个壁面')))+
      Object.entries(WALLS).map(([key,label])=>section(label,boundary(cfg,`room.walls.${key}`,'边界类型'))).join('');
  case 'tube-boundary':
    return section('起点一端',boundary(cfg,'tube.start_bc','端面类型',true))+
      section('末端一端',boundary(cfg,'tube.end_bc','端面类型',true))+
      section('圆柱管壁',boundary(cfg,'tube.wall_bc','管壁类型'));
  case 'mic-boundary':
    return section('实体感声面',boundary(cfg,'mic.face_bc','端面类型'))+
      (cfg.mic.model==='solid'?'':note('当前麦克风模型没有实体。感声面边界在选择实体圆柱探头后生效。'));
  case 'mesh':
    return section('尺寸与单元',
      select(cfg,'mesh.preset','网格预设',PRESETS)+select(cfg,'mesh.order','有限元阶次',{1:'P1 · 线性',2:'P2 · 二次'},'integer')+
      number(cfg,'mesh.max_size','全域尺寸上限','m',a,'optional')+
      number(cfg,'mesh.local_size','局部目标尺寸','m',a,'optional'))+
      section('稀疏求解器',select(cfg,'mesh.solver','算法',{direct:'直接求解',gmres:'GMRES',bicgstab:'BiCGSTAB'}))+
      note('尺寸留空时自动按研究最高频率限制全域尺寸，并在管内、管口和换能器周围局部加密。')+
      actions(job('mesh','生成网格'),action('mesh-display','查看剖切控制'));
  case 'study':
    return section('单频计算',number(cfg,'study.frequency','频率','Hz',{min:.01})+actions(job('field','计算单频声场')))+
      section('扫频设置',number(cfg,'study.start','起始','Hz',{min:.01})+number(cfg,'study.stop','结束','Hz',{min:.01})+
        number(cfg,'study.count','频点数','',{min:2,step:1})+actions(job('sweep','开始扫频')))+
      note('同一网格内复用已组装的有限元矩阵。');
  case 'compare':
    return section('三工况对照','<div class="study-list"><span><b>A</b> 高吸声房间 + 管 + 扬声器</span><span><b>B</b> 当前房间边界 + 管 + 扬声器</span><span><b>C</b> 空房间 + 扬声器</span></div>')+
      note('使用当前扫频设置。对照表汇报峰位、幅值、Q 值和相对工况 A 的变化。')+actions(job('compare','计算三工况'));
  case 'sensitivity':
    return section('扫描参数',select(cfg,'study.sweep_parameter','参数',SWEEP_PARAMETERS)+
      text('扫描值（逗号分隔）','study.sweep_values',cfg.study.sweep_values.join(', ')))+
      note('使用当前扫频设置，依次替换所选参数，并比较峰值和频带均方根误差。')+
      actions(job('sensitivity','运行参数扫描'));
  case 'mesh-display':
    return section('四面体剖切',checkbox(display,'clip','启用剖切','display')+
      select(display,'clipAxis','剖切方向',{x:'沿 X · YZ 平面',y:'沿 Y · XZ 平面',z:'沿 Z · XY 平面'},'display',false)+
      range(display,'clipPosition','剖切位置'))+note('浅橙线为剖面与四面体的交线。');
  case 'display': {
    const [lo,hi] = ui.range;
    return section('色标',
      select(display,'quantity','物理量',{pa:'|p| · Pa',spl:'SPL · dB',real:'Re(p) · Pa',phase:'相位 · °'},'display')+
      select(display,'palette','配色',Object.fromEntries(Object.keys(PALETTES).map(name=>[name,name])),'display',false)+
      number(display,'minimum','下限','',{},'display-number')+number(display,'maximum','上限','',{},'display-number')+
      note(`自动范围 ${escape(formatNumber(lo))} 至 ${escape(formatNumber(hi))}`))+
      section('剖面',
        checkbox(display,'x','X 切面','display',false)+range(display,'xPosition','X 位置')+
        checkbox(display,'y','Y 切面','display',false)+range(display,'yPosition','Y 位置')+
        checkbox(display,'z','Z 切面','display',false)+range(display,'zPosition','Z 位置')+
        checkbox(display,'tubeAxis','沿管轴纵剖面','display',false)+
        checkbox(display,'tubeCross','沿管轴横截面','display',false)+range(display,'tubeCrossPosition','沿管位置'))+
      section('三维叠加',
        checkbox(display,'surface','管壁与房间表面','display',false)+checkbox(display,'iso','等值面','display')+
        (display.iso?number(display,'threshold','等值面阈值',UNITS[display.quantity].split(' · ').at(-1),{},'display-number')+
        range(display,'opacity','等值面透明度',.08,.95,.01):'')+
        checkbox(display,'vector','质点振速箭头','display',false)+
        select(cfg,'study.field_resolution','下次求解箭头采样',{1:'常规',2:'加密'},'integer'))+
      section('相位动画',actions(action('toggle-animation',display.playing?'暂停':'播放'))+
        range(display,'phase','相位角',0,(Math.PI*2).toFixed(6),.015)+
        range(display,'speed','播放速度',.1,2,.05,'周/s'));
  }
  case 'exports':
    return section('工作台结果',actions(action('export-csv','声压 CSV','',!ui.hasCsv),action('export-vtu',ui.hasField?'三维场 VTU':'网格 VTU','',!ui.hasVtu),action('export-screenshot','视口 PNG','',ui.mode==='charts')))+
      note('VTU 可在 ParaView 中查看复声压和对应的网格。');
  default:
    return '';
  }
}
export function formatNumber(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  if (value !== 0 && (Math.abs(value) < 0.01 || Math.abs(value) >= 1e5)) return value.toExponential(2);
  return value.toLocaleString('zh-CN',{maximumFractionDigits:3});
}
