import {fetchAttention, renderAttention} from './extra/attention.js';
import {renderEmbeddings} from './extra/embedding.js';

const el = id => document.getElementById(id);
const create = (tag, text) => Object.assign(document.createElement(tag), text === undefined ? {} : {textContent:text});
function storage(key, fallback) {
  try {
    const value = localStorage.getItem(key);
    if (value === null) return fallback;
    if (key === 'trendmill.backend' && /^https?:\/\//.test(value)) return value;
    if (key.startsWith('trendmill.project.') && /^\d+$/.test(value)) return value;
    return JSON.parse(value);
  } catch {
    return fallback;
  }
}
function remember(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* Preferences are optional. */ }
}
const localBackend = location.origin;
const configuredProjectsKey = 'trendmill.projects';
let projects = storage(configuredProjectsKey, null);
let projectDraft = [];
let project = '';
let runs = [];
const metricTypes = {
  scalars:'Scalars',images:'Images',histograms:'Histograms',attention:'Image Attention',
  embeddings:'Embeddings',text:'Text'
};
const primaryKinds = ['scalars','images'];
const metricKinds = Object.keys(metricTypes);
let activeKind = 'scalars';
let settings = {off:[], panels:[], initialized:[], collapsed:[], resolution:'auto', smoothing:0,
  showMinMax:true, paletteRuns:[], runColors:{}};
let generation = 0;
let catalogSignature = '';
const panels = new Map();
const groups = new Map();
const scalarCache = new Map();
let scalarGroupRoot;
let scalarGroupSequence = 0;
let smoothingTimer;
const palette = ['#a8e6cf','#ffcad4','#c9c3ff','#ffe6a7','#a9d8ff','#d2f0a5',
  '#e7b7ff','#ffc2a1','#9be3e1','#f1d0b5','#b8c7ff','#f0b7d3'];
function defaultRunColor(run) {
  return palette[Math.max(0,settings.paletteRuns.indexOf(run)) % palette.length];
}
function runColor(run) {
  return Object.hasOwn(settings.runColors,run) ? settings.runColors[run] : defaultRunColor(run);
}
function toHsv(hex) {
  const [r,g,b] = hex.slice(1).match(/../g).map(channel => parseInt(channel,16)/255);
  const max = Math.max(r,g,b), range = max-Math.min(r,g,b);
  const sector = !range ? 0 : max === r ? (g-b)/range
    : max === g ? (b-r)/range+2 : (r-g)/range+4;
  return [Math.round((sector*60+360)%360)%360,Math.round(max ? range/max*100 : 0),Math.round(max*100)];
}
function fromHsv(hue,saturation,value) {
  const s = saturation/100, v = value/100;
  const channel = offset => {
    const k = (offset+hue/60)%6;
    const component = v-v*s*Math.max(0,Math.min(k,4-k,1));
    return Math.round(component*255).toString(16).padStart(2,'0');
  };
  return '#' + channel(5) + channel(3) + channel(1);
}
function editRunColor(run,label=run) {
  const dialog = el('runColorPicker');
  const inputs = ['hue','saturation','value'].map(el);
  el('runColorTitle').textContent = label;
  const show = color => {
    dialog.style.setProperty('--picker-color',color);
    el('runColorHex').textContent = color;
    inputs.forEach((input,index) => {
      el(input.id+'Value').textContent = input.value+(index === 0 ? '°' : '%');
    });
  };
  const load = color => {
    toHsv(color).forEach((value,index) => { inputs[index].value = value; });
    show(color);
  };
  const apply = color => {
    if (color === defaultRunColor(run)) delete settings.runColors[run];
    else settings.runColors = {...settings.runColors,[run]:color};
    show(color);
    save();
    for (const button of el('runs').querySelectorAll('.run-swatch')) {
      if (button.dataset.run === run) button.style.setProperty('--run-color',color);
    }
    for (const caption of document.querySelectorAll('.image-panel-caption')) {
      if (caption.dataset.run === run) caption.style.setProperty('--run-color',color);
    }
    for (const state of panels.values()) {
      state.redraw?.();
      state.entropy?.redraw?.();
    }
  };
  for (const input of inputs) input.oninput = () => apply(fromHsv(...inputs.map(field => Number(field.value))));
  el('resetRunColor').onclick = () => {
    const color = defaultRunColor(run);
    load(color);
    apply(color);
  };
  load(runColor(run));
  dialog.showModal();
}
const status = message => { el('status').textContent = message; };
const projectKey = () => 'trendmill.projectView.' + project;
const save = () => remember(projectKey(), settings);
const runKey = run => run.key ?? run.name;
const runLabel = run => run.host ? run.host + ' · ' + run.name : run.name;
const runApi = (run,suffix) => run.backend + '/api/v1/projects/' + run.projectId + suffix;
function groupRunsByProject(items) {
  const groups = new Map();
  for (const run of items) {
    const key = JSON.stringify([run.backend,run.projectId]);
    if (!groups.has(key)) groups.set(key,{backend:run.backend,projectId:run.projectId,runs:[]});
    groups.get(key).runs.push(run);
  }
  return [...groups.values()];
}
const projectBaseName = path => path.trim().replace(/[\\/]+$/,'').split(/[\\/]/).at(-1) || path;
function updateDocumentTitle() {
  const name = projects?.find(entry => entry.id === project)?.name;
  document.title = name ? 'Trendmill · ' + name : 'Trendmill';
}
async function requestAt(host,path,data) {
  const response = await fetch(host + '/api/v1' + path, {
    signal: AbortSignal.timeout(5000),
    ...(data === undefined ? {} : {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)
    })
  });
  if (!response.ok) throw Error(await response.text() || response.statusText);
  return response;
}
function options(id, entries, selected) {
  el(id).replaceChildren(...entries.map(([value,label]) => new Option(label,value)));
  el(id).value = selected;
}
function tree(parent, entries, changed, groupChanged) {
  const opened = new Set([...parent.querySelectorAll('details[open]')].map(node => node.dataset.path));
  const known = new Set([...parent.querySelectorAll('details')].map(node => node.dataset.path));
  parent.replaceChildren();
  let branches = new Map();
  let host;
  for (const entry of entries) {
    if (entry.host !== undefined && entry.host !== host) {
      host = entry.host;
      branches = new Map();
      const heading = create('div',host);
      heading.className = 'tree-host-heading';
      parent.append(heading);
    }
    const parts = entry.path.split('/');
    let container = parent;
    for (let i=0; i<parts.length-1; i++) {
      const prefix = parts.slice(0,i+1).join('/');
      if (!branches.has(prefix)) {
        const branchRow = create('div');
        branchRow.className = 'tree-branch';
        const branch = create('details');
        branch.dataset.path = prefix;
        branch.open = !known.has(prefix) || opened.has(prefix);
        branch.append(create('summary',parts[i]));
        branchRow.append(branch);
        if (groupChanged) {
          const descendants = entries.filter(item => item.path === prefix || item.path.startsWith(prefix + '/'));
          const selected = descendants.filter(item => item.checked).length;
          const allSelected = descendants.length > 0 && selected === descendants.length;
          const toggle = create('button');
          toggle.type = 'button';
          toggle.className = 'tree-group-toggle';
          toggle.setAttribute('role','checkbox');
          toggle.setAttribute('aria-checked',allSelected ? 'true' : selected ? 'mixed' : 'false');
          toggle.setAttribute('aria-label',`${allSelected ? 'Disable' : 'Enable'} all metrics under /${prefix}`);
          toggle.title = allSelected ? 'Disable all metrics in this group' : 'Enable all metrics in this group';
          toggle.onclick = event => {
            event.preventDefault();
            event.stopPropagation();
            groupChanged(prefix,descendants,allSelected);
          };
          branchRow.append(toggle);
        }
        container.append(branchRow);
        branches.set(prefix,branch);
      }
      container = branches.get(prefix);
    }
    const label = create('label');
    if (parent.id === 'metrics') label.title = entry.path;
    const box = create('input');
    box.type = 'checkbox';
    box.checked = entry.checked;
    box.onchange = () => changed(entry.key,box.checked);
    label.append(box, create('span',parts.at(-1) + (entry.kind === 'images' ? ' · image' : '')));
    if (entry.color) {
      const row = create('div');
      row.className = 'run-row';
      const swatch = create('button');
      swatch.type = 'button';
      swatch.className = 'run-swatch';
      swatch.dataset.run = entry.key;
      swatch.setAttribute('aria-label','Change color for ' + (entry.label ?? entry.key));
      swatch.style.setProperty('--run-color',entry.color);
      swatch.onclick = () => editRunColor(entry.key,entry.label ?? entry.key);
      const live = create('button','Live');
      live.type = 'button';
      live.setAttribute('aria-label','Open live previews for ' + entry.label);
      live.onclick = () => openLive(runs.find(run => runKey(run) === entry.key));
      row.append(swatch,label,live);
      container.append(row);
    } else container.append(label);
  }
}
function renderTrees() {
  tree(el('runs'), [...runs].sort((a,b) => a.host.localeCompare(b.host) || a.name.localeCompare(b.name)).map(run => ({
    path:run.name,key:runKey(run),host:run.host,label:runLabel(run),
    checked:!settings.off.includes(runKey(run)),color:runColor(runKey(run))
  })), (key,on) => {
    settings.off = on ? settings.off.filter(item => item !== key) : [...settings.off,key];
    save(); updatePanels();
  });
  const tags = new Map();
  for (const run of runs) for (const path of run[activeKind] ?? []) {
    const key = JSON.stringify([activeKind,path]);
    const hostKey = JSON.stringify([run.host,key]);
    if (!tags.has(hostKey)) tags.set(hostKey,{key,path,host:run.host,checked:settings.panels.includes(key)});
  }
  const metricEntries = [...tags.values()].sort((a,b) => a.host.localeCompare(b.host) || a.path.localeCompare(b.path));
  tree(el('metrics'), metricEntries, (key,on) => {
    settings.panels = on ? [...new Set([...settings.panels,key])] : settings.panels.filter(item => item !== key);
    save(); renderTrees(); updatePanels();
  }, (_prefix,descendants,allSelected) => {
    const keys = new Set(descendants.map(entry => entry.key));
    settings.panels = allSelected
      ? settings.panels.filter(key => !keys.has(key))
      : [...new Set([...settings.panels,...keys])];
    save(); renderTrees(); updatePanels();
  });
}
function disclosure(node, title, key) {
  node.append(create('summary',title));
  node.open = !settings.collapsed.includes(key);
  node.ontoggle = () => {
    if (!node.isConnected || node.open === !settings.collapsed.includes(key)) return;
    settings.collapsed = node.open
      ? settings.collapsed.filter(item => item !== key)
      : [...settings.collapsed,key];
    save();
    if (node.open) updatePanels();
  };
}

function panel(key) {
  const [kind,tag] = JSON.parse(key);
  const isText = kind === 'text';
  const card = create(isText ? 'details' : 'section');
  card.className = isText ? 'metric-panel text-panel' : 'metric-panel';
  const controls = create('div');
  controls.className = 'controls';
  const body = create('div');
  if (kind === 'images') {
    body.className = 'image-panel-body';
    body.addEventListener('click', event => {
      const image = event.target.closest('img');
      if (!image || !body.contains(image)) return;
      const expanded = image.classList.toggle('image-expanded');
      if (expanded) state.expandedImages.add(image.dataset.run);
      else state.expandedImages.delete(image.dataset.run);
      image.setAttribute('aria-expanded',String(expanded));
      image.title = expanded ? 'Click to fit image' : 'Click to view full size';
    });
    body.addEventListener('keydown', event => {
      if ((event.key === 'Enter' || event.key === ' ') && event.target.matches('img')) {
        event.preventDefault();
        event.target.click();
      }
    });
  }
  const state = {kind,tag,card,body,controls,version:0,expandedImages:new Set()};
  if (kind !== 'scalars') {
    const label = create('label','Step ');
    const stepLabel = create('output');
    const slider = create('input');
    slider.type = 'range';
    slider.min = '0';
    slider.setAttribute('aria-label',({images:'Image step',histograms:'Histogram step',attention:'Attention step',embeddings:'Embedding step',text:'Text snapshot step'})[kind]);
    slider.oninput = () => {
      state.selectedStep = state.steps[Number(slider.value)];
      refreshPanel(state,true);
    };
    label.append(stepLabel,slider);
    controls.append(label);
    Object.assign(state,{slider, stepLabel, steps:[]});
  }
  const parts = tag.split('/');
  const title = parts.pop();
  if (isText) {
    disclosure(card,title,'text-panel:'+key);
    const close = create('button','×');
    close.type = 'button';
    close.className = 'text-panel-close';
    close.setAttribute('aria-label','Close ' + tag + ' text window');
    close.title = 'Close text window';
    close.onclick = () => closePanel(key);
    card.append(close);
  } else {
    const heading = create('div');
    heading.className = 'metric-panel-heading';
    const headingTitle = create('h3');
    headingTitle.className = 'metric-panel-title';
    if (kind === 'scalars' && parts.length) {
      const prefix = create('span',parts.join('/')+'/');
      prefix.className = 'scalar-path-prefix';
      headingTitle.append(prefix,document.createTextNode(title));
    } else headingTitle.textContent = title;
    heading.append(headingTitle);
    if (kind === 'scalars') {
      const close = create('button','×');
      close.type = 'button';
      close.className = 'text-panel-close';
      close.setAttribute('aria-label','Close scalar panel ' + tag);
      close.title = 'Close scalar panel';
      close.onclick = () => closePanel(key);
      heading.append(close);
    }
    card.append(heading);
  }
  if (kind !== 'scalars') card.append(controls);
  card.append(body);
  if (kind === 'attention') {
    state.attention = new Map();
    state.heads = new Map();
  }
  if (kind === 'histograms') {
    const stat = create('section');
    stat.className = 'histogram-stat';
    const title = create('h3','Normalized entropy over time');
    title.title = 'Shannon entropy divided by the logarithm of the number of bins';
    const statBody = create('div');
    stat.append(title,statBody);
    card.append(stat);
    state.entropy = {body:statBody,card,series:[],yRange:[0,1]};
  }
  card.setAttribute('aria-label',tag);
  panelGroup(parts).grid.append(card);
  if (kind === 'scalars' || kind === 'histograms') {
    let width = card.clientWidth;
    state.resizeObserver = new ResizeObserver(() => {
      if (width === card.clientWidth) return;
      width = card.clientWidth;
      refreshPanel(state);
    });
    state.resizeObserver.observe(card);
  }
  return state;
}
function closePanel(key) {
  settings.panels = settings.panels.filter(item => item !== key);
  save();
  renderTrees();
  updatePanels();
}
function axisGrid(min, max, pixels, labelSpacing, {integer = false, snap = false} = {}) {
  if (min === max) {
    const padding = integer ? 1 : Math.abs(min) * .05 || 1;
    min = integer ? Math.max(0,min-padding) : min-padding;
    max += padding;
  }
  const intervals = Math.max(1,Math.floor(pixels/labelSpacing));
  const target = Math.max(integer ? 1 : Number.MIN_VALUE,(max/intervals)-(min/intervals));
  const magnitude = 10 ** Math.floor(Math.log10(target)) || Number.MIN_VALUE;
  const step = [1,2,2.5,5,10].map(value => value*magnitude)
    .find(value => value >= target && (!integer || Number.isInteger(value))) ?? target;
  const first = snap ? Math.floor(min/step+1e-10) : Math.ceil(min/step-1e-10);
  const last = snap ? Math.ceil(max/step-1e-10) : Math.floor(max/step+1e-10);
  const ticks = [];
  for (let index = 0; index <= last-first && index < intervals+3; index++) {
    ticks.push((first+index)*step || 0);
  }
  return {min:snap ? Math.min(min,ticks[0] ?? min) : min,
    max:snap ? Math.max(max,ticks.at(-1) ?? max) : max, ticks, step};
}
const stepLabel = new Intl.NumberFormat(undefined,{maximumFractionDigits:0});
function valueLabel(value, step) {
  if (value === 0) return '0';
  const exponent = Math.floor(Math.log10(Math.abs(value)));
  const decimals = Math.max(0,1-Math.floor(Math.log10(step)));
  if (exponent < -3 || exponent >= 6) {
    const precision = Math.max(1,Math.min(16,exponent-Math.floor(Math.log10(step))+2));
    return Number(value.toPrecision(precision)).toExponential();
  }
  return Number(value.toFixed(Math.min(16,decimals))).toString();
}
function plotGrid(canvas, {x0,x1,y0,y1}, {
  snap = true, steps = true, counts = false, scale = devicePixelRatio
} = {}) {
  const w = canvas.clientWidth || 480, h = canvas.clientHeight || 235;
  canvas.width = Math.round(w*scale); canvas.height = Math.round(h*scale);
  const ctx = canvas.getContext('2d'); ctx.scale(canvas.width/w,canvas.height/h);
  const top = 14, bottom = h-29;
  ctx.font = '11px system-ui';
  const yGrid = axisGrid(y0,y1,bottom-top,42,{snap,integer:counts});
  const yLabels = yGrid.ticks.map(value => valueLabel(value,yGrid.step));
  const yLabelWidth = Math.max(0,...yLabels.map(label => ctx.measureText(label).width));
  const labelWidth = Math.max(...[x0,x1].map(value => ctx.measureText(steps
    ? stepLabel.format(value) : valueLabel(value,Math.abs(x1-x0)/10 || 1)).width));
  const left = Math.max(40,yLabelWidth+12,labelWidth/2+4);
  const right = w-Math.max(16,labelWidth/2+6);
  const xGrid = axisGrid(x0,x1,right-left,Math.max(65,labelWidth+20),{integer:steps,snap});
  ({min:x0,max:x1} = xGrid);
  ({min:y0,max:y1} = yGrid);
  const x = step => left + (step-x0)/(x1-x0 || 1)*(right-left);
  const y = value => bottom - (value-y0)/(y1-y0 || 1)*(bottom-top);
  const theme = getComputedStyle(ctx.canvas);
  ctx.fillStyle = theme.getPropertyValue('--muted').trim();
  ctx.strokeStyle = theme.getPropertyValue('--line').trim();
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.beginPath();
  for (const [index,value] of yGrid.ticks.entries()) {
    const py = y(value);
    ctx.moveTo(left,py);
    ctx.lineTo(right,py);
    ctx.fillText(yLabels[index],left-7,py);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const step of xGrid.ticks) {
    const px = x(step);
    ctx.moveTo(px,top);
    ctx.lineTo(px,bottom);
    ctx.fillText(steps ? stepLabel.format(step) : valueLabel(step,xGrid.step),px,bottom+6);
  }
  ctx.stroke();
  return {ctx,x,y,w,h,left,right,top,bottom,x0,x1,y0,y1};
}

function seriesBounds(series) {
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  for (const {points} of series) for (const point of points) {
    x0=Math.min(x0,point.step); x1=Math.max(x1,point.step);
    y0=Math.min(y0,point.min); y1=Math.max(y1,point.max);
  }
  return {x0,x1,y0,y1};
}

function paintChart(canvas, series, view, yRange, scalar, bounds) {
  let {x0,x1,y0,y1} = view ?? bounds;
  if (!view && yRange) [y0,y1] = yRange;
  const {ctx,x,y,...frame} = plotGrid(canvas,{x0,x1,y0,y1},{
    snap:!view,scale:scalar ? Math.max(devicePixelRatio,2) : devicePixelRatio
  });
  const {left,right,top,bottom} = frame;
  const bucketCount = scalar && settings.resolution === 'auto'
    ? Math.max(30,Math.floor(frame.w/2)) : undefined;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left,top,right-left,bottom-top);
  ctx.clip();
  for (const {points:source,run,runKey:key} of series) {
    const points = scalar ? displayPoints(source,frame.x0,frame.x1,bucketCount) : source;
    ctx.strokeStyle=ctx.fillStyle=runColor(key ?? run);
    if (!scalar || settings.showMinMax) {
      ctx.globalAlpha=.35;
      ctx.lineWidth=1;
      ctx.lineCap='round';
      for (const [index,p] of points.entries()) {
        const px = x(p.step);
        if (px < left || px > right) continue;
        const previous = points[index-1];
        const next = points[index+1];
        if (scalar && ((previous && px-x(previous.step) <= 2) ||
            (next && x(next.step)-px <= 2))) continue;
        ctx.beginPath();
        ctx.moveTo(px,y(p.min));
        ctx.lineTo(px,y(p.max));
        ctx.stroke();
      }
    }
    ctx.globalAlpha=1;
    ctx.lineWidth=1;
    ctx.lineJoin='round';
    ctx.lineCap='round';
    ctx.beginPath();
    points.forEach((p,index) => {
      if (index) ctx.lineTo(x(p.step),y(p.avg));
      else ctx.moveTo(x(p.step),y(p.avg));
    });
    ctx.stroke();
    if(points.length===1){const p=points[0];ctx.fillRect(x(p.step)-2,y(p.avg)-2,4,4);}
  }
  ctx.restore();
  return frame;
}

function smoothPoints(points, radius) {
  if (!radius) return points;
  const smoothed = [];
  let sum = 0, start = 0, end = 0;
  points.forEach((point,index) => {
    const first = Math.max(0,index-radius), afterLast = Math.min(points.length,index+radius+1);
    while (end < afterLast) sum += points[end++].avg;
    while (start < first) sum -= points[start++].avg;
    smoothed.push({...point,avg:sum/(end-start)});
  });
  return smoothed;
}

function lowerBound(points, step) {
  let low = 0, high = points.length;
  while (low < high) {
    const middle = (low+high) >>> 1;
    if (points[middle].step < step) low = middle+1;
    else high = middle;
  }
  return low;
}

function upperBound(points, step) {
  let low = 0, high = points.length;
  while (low < high) {
    const middle = (low+high) >>> 1;
    if (points[middle].step <= step) low = middle+1;
    else high = middle;
  }
  return low;
}

function displayPoints(points, x0, x1, bucketCount) {
  if (points.length < 2) return points;
  const first = lowerBound(points,x0), afterLast = upperBound(points,x1);
  const from = Math.max(0,first-1), to = Math.min(points.length,afterLast+1);
  if (!bucketCount) return points.slice(from,to);
  if (to-from <= bucketCount*2) return points.slice(from,to);
  const width = (x1-x0)/bucketCount || 1;
  const buckets = new Map();
  for (let index=first; index<afterLast; index++) {
    const point = points[index];
    const bucket = Math.floor((point.step-x0)/width);
    buckets.set(bucket,buckets.has(bucket) ? mergePoints(buckets.get(bucket),point) : {...point});
  }
  return [ ...(first ? [points[first-1]] : []), ...buckets.values(),
    ...(afterLast < points.length ? [points[afterLast]] : []) ];
}

function mergePoints(left, right) {
  const count = left.count+right.count;
  return {...left,
    step:left.step*(left.count/count)+right.step*(right.count/count),
    avg:left.avg*(left.count/count)+right.avg*(right.count/count),
    min:Math.min(left.min,right.min),max:Math.max(left.max,right.max),count};
}

function drawHistogram(state, series) {
  const rows = series.filter(item => item.snapshot);
  state.redraw = undefined;
  if (!rows.length) {
    state.body.replaceChildren(create('p','No histograms at or before this step.'));
    return;
  }
  const plot = create('div');
  plot.className = 'plot histogram-plot';
  const canvas = create('canvas');
  canvas.setAttribute('aria-label','Histogram. Horizontal axis shows bin values and vertical axis shows counts.');
  const tooltip = create('div');
  tooltip.className = 'plot-tooltip';
  tooltip.setAttribute('role','tooltip');
  tooltip.hidden = true;
  plot.append(canvas,tooltip);
  state.body.replaceChildren(plot);
  const x0 = Math.min(...rows.map(({snapshot}) => snapshot.bins[0]));
  const x1 = Math.max(...rows.map(({snapshot}) => snapshot.bins.at(-1)));
  const y1 = Math.max(1,...rows.map(({snapshot}) => Math.max(...snapshot.counts)));
  let frame;
  state.redraw = () => {
    if (!canvas.isConnected || state.card.closest('details:not([open])')) return;
    frame = plotGrid(canvas,{x0,x1,y0:0,y1},{steps:false,counts:true});
    const {ctx,x,y,bottom} = frame;
    tooltip.replaceChildren();
    for (const {run,runKey:key,snapshot} of rows) {
      const color = runColor(key ?? run);
      ctx.fillStyle = ctx.strokeStyle = color;
      for (const [index,count] of snapshot.counts.entries()) {
        if (!count) continue;
        const left = x(snapshot.bins[index]), width = x(snapshot.bins[index+1])-left;
        const top = y(count), height = bottom-top;
        ctx.globalAlpha = .26;
        ctx.fillRect(left,top,width,height);
        ctx.globalAlpha = 1;
        if (width > 2) ctx.strokeRect(left+.5,top+.5,width-1,Math.max(0,height-1));
      }
      const row = create('div');
      row.className = 'tooltip-row';
      const swatch = create('span');
      swatch.className = 'tooltip-swatch';
      swatch.style.setProperty('--run-color',color);
      row.append(swatch,create('span',run+' · step '+stepLabel.format(snapshot.step)));
      tooltip.append(row);
    }
  };
  state.redraw();
  canvas.onpointermove = event => {
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX-bounds.left, y = event.clientY-bounds.top;
    tooltip.hidden = x < frame.left || x > frame.right || y < frame.top || y > frame.bottom;
    if (!tooltip.hidden) {
      tooltip.style.left = Math.max(4,Math.min(x+12,frame.w-tooltip.offsetWidth-4))+'px';
      tooltip.style.top = Math.max(4,Math.min(y+12,frame.h-tooltip.offsetHeight-4))+'px';
    }
  };
  canvas.onpointerleave = () => { tooltip.hidden = true; };
}

function drawEntropy(state) {
  clearTimeout(state.wheelTimer);
  state.wheelTimer = undefined;
  draw(state,state.series,() => drawEntropy(state));
}

function draw(state, series, refresh = () => draw(state,series)) {
  const {body, view} = state;
  state.tooltip?.remove();
  state.tooltip = undefined;
  state.redraw = undefined;
  if (!view && !series.some(item => item.points.length)) {
    body.replaceChildren(create('p','No samples in this range.'));
    return;
  }
  const canvas = create('canvas');
  const plot = create('div');
  plot.className = 'plot';
  const box = create('div');
  box.className = 'zoom-box';
  box.hidden = true;
  const tooltip = create('div');
  tooltip.className = 'plot-tooltip';
  tooltip.setAttribute('role','tooltip');
  tooltip.hidden = true;
  if (state.kind === 'scalars') {
    plot.append(canvas,box);
    tooltip.classList.add('cursor-tooltip');
    document.body.append(tooltip);
    state.tooltip = tooltip;
  } else plot.append(canvas,box,tooltip);
  body.replaceChildren(plot);
  const bounds = seriesBounds(series);
  state.series = series;
  state.bounds = bounds;
  let geometry = paintChart(canvas,series,view,state.yRange,state.kind === 'scalars',bounds);
  canvas.setAttribute('aria-label','Scalar plot. Drag to zoom. Alt-drag to pan. Alt-scroll to zoom. Double-click to reset.');
  canvas.tabIndex = 0;
  const position = (event, frame) => {
    const bounds = canvas.getBoundingClientRect();
    return {x:(event.clientX-bounds.left)*frame.w/bounds.width,
      y:(event.clientY-bounds.top)*frame.h/bounds.height};
  };
  const contains = (point,frame) => point.x >= frame.left && point.x <= frame.right
    && point.y >= frame.top && point.y <= frame.bottom;
  const limit = (point,frame) => ({
    x:Math.max(frame.left,Math.min(frame.right,point.x)),
    y:Math.max(frame.top,Math.min(frame.bottom,point.y))
  });
  const stepAt = (px,frame) => frame.x0+(px-frame.left)/(frame.right-frame.left)*(frame.x1-frame.x0);
  const valueAt = (py,frame) => frame.y0+(frame.bottom-py)/(frame.bottom-frame.top)*(frame.y1-frame.y0);
  const nearestIndex = (points,target) => {
    const index = lowerBound(points,target);
    if (index === 0) return 0;
    if (index === points.length) return points.length-1;
    return target-points[index-1].step <= points[index].step-target ? index-1 : index;
  };
  const yFormat = new Intl.NumberFormat(undefined,{maximumSignificantDigits:6});
  let visibleSeriesFrame;
  let visibleSeries = [];
  const showTooltip = () => {
    const point = state.hoverPoint && position(state.hoverPoint,geometry);
    if (!point || !contains(point,geometry) || state.dragging) {
      tooltip.hidden = true;
      return;
    }
    const target = stepAt(point.x,geometry);
    if (visibleSeriesFrame !== geometry) {
      visibleSeriesFrame = geometry;
      visibleSeries = series.filter(item => {
        const first = lowerBound(item.points,geometry.x0);
        return first < item.points.length && item.points[first].step <= geometry.x1
          || first > 0 && first <= item.points.length;
      });
    }
    let snappedStep, distance = Infinity;
    for (const item of visibleSeries) {
      const index = lowerBound(item.points,target);
      for (const candidate of [item.points[index-1],item.points[index]]) {
        if (!candidate || candidate.step < geometry.x0 || candidate.step > geometry.x1) continue;
        const delta = Math.abs(candidate.step-target);
        if (delta < distance) {distance=delta;snappedStep=candidate.step;}
      }
    }
    if (snappedStep === undefined) {
      tooltip.hidden = true;
      return;
    }
    const rows = [];
    const heading = create('div');
    heading.className = 'tooltip-row';
    heading.append(create('span','Step '+stepLabel.format(snappedStep)));
    rows.push(heading);
    for (const item of visibleSeries) {
      const index = nearestIndex(item.points,snappedStep);
      const sample = item.points[index];
      const row = create('div');
      row.className = 'tooltip-row';
      const swatch = create('span');
      swatch.className = 'tooltip-swatch';
        swatch.style.setProperty('--run-color',runColor(item.runKey ?? item.run));
      row.append(swatch,create('span',item.run+' · '+yFormat.format(sample.avg)));
      rows.push(row);
    }
    tooltip.replaceChildren(...rows);
    tooltip.hidden = rows.length < 2;
    if (!tooltip.hidden) {
      if (state.kind === 'scalars') {
        const {clientX,clientY} = state.hoverPoint;
        tooltip.style.left = Math.max(4,Math.min(clientX+12,innerWidth-tooltip.offsetWidth-4))+'px';
        tooltip.style.top = Math.max(4,Math.min(clientY-tooltip.offsetHeight-12,innerHeight-tooltip.offsetHeight-4))+'px';
      } else {
        tooltip.style.left = Math.max(4,Math.min(point.x+12,geometry.w-tooltip.offsetWidth-4))+'px';
        tooltip.style.top = Math.max(4,Math.min(point.y-tooltip.offsetHeight-12,geometry.h-tooltip.offsetHeight-4))+'px';
      }
    }
  };
  state.redraw = () => {
    if (!canvas.isConnected || state.card.closest('details:not([open])')) return;
    geometry = paintChart(canvas,series,state.view,state.yRange,state.kind === 'scalars',bounds);
    showTooltip();
  };
  const showView = next => {
    if (Object.values(next).every(Number.isFinite) && next.x1 > next.x0 && next.y1 > next.y0) {
      state.view = next;
      geometry = paintChart(canvas,series,next,state.yRange,state.kind === 'scalars',bounds);
      showTooltip();
    }
  };
  const stopWheel = () => {
    clearTimeout(state.wheelTimer);
    state.wheelTimer = undefined;
  };
  let drag;
  const clear = () => {
    drag = undefined;
    state.dragging = false;
    box.hidden = true;
    canvas.style.cursor = '';
  };
  canvas.onpointerdown = event => {
    if (event.button !== 0 || drag) return;
    const start = position(event,geometry);
    if (!contains(start,geometry)) return;
    const pendingWheel = state.wheelTimer !== undefined;
    stopWheel();
    canvas.focus({preventScroll:true});
    canvas.setPointerCapture(event.pointerId);
    drag = {start,frame:geometry,pan:event.altKey,pointer:event.pointerId,pendingWheel};
    state.dragging = true;
    tooltip.hidden = true;
    if (drag.pan) canvas.style.cursor = 'grabbing';
  };
  function panTo(end) {
    const {start,frame} = drag;
    const dx = stepAt(start.x,frame)-stepAt(end.x,frame);
    const dy = valueAt(start.y,frame)-valueAt(end.y,frame);
    if (dx || dy || geometry !== frame) showView({x0:frame.x0+dx,x1:frame.x1+dx,y0:frame.y0+dy,y1:frame.y1+dy});
  }
  canvas.onpointerleave = () => {
    if (canvas.isConnected) state.hoverPoint = undefined;
    tooltip.hidden = true;
  };
  canvas.onpointermove = event => {
    state.hoverPoint = {clientX:event.clientX,clientY:event.clientY};
    if (!drag) { showTooltip(); return; }
    if (event.pointerId !== drag.pointer) return;
    const {start,frame,pan} = drag;
    const point = position(event,frame);
    if (pan) { panTo(point); return; }
    const end = limit(point,frame);
    box.hidden = false;
    Object.assign(box.style,{
      left: Math.min(start.x,end.x)+'px', top: Math.min(start.y,end.y)+'px',
      width: Math.abs(end.x-start.x)+'px', height: Math.abs(end.y-start.y)+'px'
    });
  };
  canvas.onpointerup = event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const {start,frame,pan} = drag;
    const point = position(event,frame);
    if (pan) panTo(point);
    else {
      const end = limit(point,frame);
      if (Math.abs(end.x-start.x) >= 5 && Math.abs(end.y-start.y) >= 5) {
        showView({
          x0:stepAt(Math.min(start.x,end.x),frame),x1:stepAt(Math.max(start.x,end.x),frame),
          y0:valueAt(Math.max(start.y,end.y),frame),y1:valueAt(Math.min(start.y,end.y),frame)
        });
      }
    }
    const changed = geometry !== frame || drag.pendingWheel;
    clear();
    if (changed) refresh();
    else showTooltip();
  };
  canvas.onpointercancel = canvas.onlostpointercapture = () => {
    if (!drag) return;
    clear();
    if (state.view) refresh();
  };
  canvas.addEventListener('wheel',event => {
    if (!event.altKey || drag) return;
    const point = position(event,geometry);
    if (!contains(point,geometry)) return;
    event.preventDefault();
    const {x0,x1,y0,y1} = geometry;
    const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? geometry.h : 1;
    const factor = Math.exp(Math.max(-1,Math.min(1,event.deltaY*units*.002)));
    const sx = Math.max(factor,1/(x1-x0));
    const x = stepAt(point.x,geometry), y = valueAt(point.y,geometry);
    showView({x0:x+(x0-x)*sx,x1:x+(x1-x)*sx,y0:y+(y0-y)*factor,y1:y+(y1-y)*factor});
    stopWheel();
    state.wheelTimer = setTimeout(() => {
      state.wheelTimer = undefined;
      refresh();
    },100);
  },{passive:false});
  const reset = () => { stopWheel(); clear(); state.view = undefined; refresh(); };
  canvas.ondblclick = event => { if (!event.altKey) reset(); };
  canvas.onkeydown = event => { if (event.key === 'Escape') reset(); };
  showTooltip();
}
async function refreshPanel(state, snapshotOnly = false) {
  if(state.dragging || state.wheelTimer || state.card.closest('details:not([open])')) return;
  const version = ++state.version;
  const active = runs.filter(run => !settings.off.includes(runKey(run)) && run[state.kind]?.includes(state.tag));
  const current = () => state.card.isConnected && state.version===version
    && !state.dragging && !state.wheelTimer && !state.card.closest('details:not([open])');
  try {
    if (!active.length) {
      state.rebuildScalar = undefined;
      state.body.replaceChildren(create('p','Enable a run with this metric.'));
      state.entropy?.body.replaceChildren();
      if (state.entropy) state.entropyLoaded = false;
      if (state.attention) state.attention.clear();
      return;
    }
    if(state.kind==='scalars'){
      const missing = active.filter(run => !scalarCache.has(JSON.stringify([runKey(run),state.tag])));
      if (missing.length) {
        const results = await Promise.all(groupRunsByProject(missing).map(async group => {
          const specs = group.runs.map(run => ({run:run.name,tag:state.tag,all:true}));
          const response = await requestAt(group.backend,`/projects/${group.projectId}/scalars`,specs);
          return {runs:group.runs,items:await response.json()};
        }));
        if (!current()) return;
        for (const group of results) group.items.forEach((item,index) => scalarCache.set(
          JSON.stringify([runKey(group.runs[index]),state.tag]),item.points));
      }
      if (!current()) return;
      const raw = active.map(run => ({run:run.name,runKey:runKey(run),
        points:scalarCache.get(JSON.stringify([runKey(run),state.tag]))}));
      state.scalarRaw = raw;
      state.rebuildScalar = () => {
        if (!state.card.isConnected || state.card.closest('details:not([open])')) return;
        draw(state,raw.map(item => ({run:item.run,runKey:item.runKey,
          points:smoothPoints(item.points,settings.smoothing)})));
      };
      state.rebuildScalar();
    } else {
      const stepKey = ({images:'image_steps',histograms:'histogram_steps',attention:'attention_steps',embeddings:'embedding_steps',text:'text_steps'})[state.kind];
      state.steps = [...new Set(active.flatMap(run => run[stepKey]?.[state.tag] ?? []))]
        .sort((a,b) => a-b);
      const last = state.steps.length-1;
      const index = state.selectedStep === undefined ? last
        : Math.max(0,state.steps.findLastIndex(step => step <= state.selectedStep));
      const to = state.steps[index];
      state.slider.disabled = last < 1;
      state.slider.max = String(Math.max(0,last));
      state.slider.value = String(Math.max(0,index));
      state.slider.setAttribute('aria-valuetext',String(to ?? 'Latest'));
      state.stepLabel.textContent = to?.toLocaleString() ?? 'Latest';
      if (state.kind === 'embeddings') {
        const items = await Promise.all(active.map(async run => {
          const query = new URLSearchParams({run:run.name,tag:state.tag});
          if (to !== undefined) query.set('step',to);
          const response = await fetch(runApi(run,'/embedding?'+query));
          if (!response.ok) return null;
          const result = await response.json();
          return result && ({
            ...result.snapshot,
            snapshot:result.snapshot,
            step:result.step,
            run:run.name,
            runName:run.name,
            backend:run.backend,
            projectId:run.projectId,
            tag:state.tag
          });
        }));
        if (!current()) return;
        renderEmbeddings(state.body,items.filter(Boolean));
        return;
      }
      if (state.kind === 'text') {
        state.controls.hidden = state.steps.length < 2;
        state.slider.disabled = state.steps.length < 2;
        const snapshots = await Promise.all(active.map(async run => {
          const query = new URLSearchParams({run:run.name,tag:state.tag});
          if (to !== undefined) query.set('step',to);
          const snapshot = await (await fetch(runApi(run,'/text?'+query))).json();
          return {run:runLabel(run),snapshot};
        }));
        if (!current()) return;
        state.body.replaceChildren(...snapshots.map(({run,snapshot}) => {
          const section = create('section');
          section.className = 'text-run';
          const title = create('h4',run+(snapshot?.step === null || snapshot?.step === undefined
            ? '' : ' · step '+stepLabel.format(snapshot.step)));
          const content = snapshot ? create('pre',snapshot.text)
            : create('p',to === undefined ? 'No text snapshot.' : 'No text at or before this step.');
          if (snapshot) content.className = 'text-snapshot';
          section.append(title,content);
          return section;
        }));
        return;
      }
      if (state.kind === 'attention') {
        const results = await Promise.all(active.map(async run => {
          const query = new URLSearchParams({run:run.name,tag:state.tag});
          if (to !== undefined) query.set('step',to);
          const key = runKey(run);
          const batch = await fetchAttention(runApi(run,'/attention?'+query),state.attention.get(key));
          return {run:runLabel(run),key,batch};
        }));
        if (!current()) return;
        const changed = state.attention.size !== results.length
          || results.some(({key,batch}) => state.attention.get(key) !== batch);
        if (changed) {
          state.attention = new Map(results.map(({key,batch}) => [key,batch]));
          renderAttention(state.body,results,state.heads);
        }
        return;
      }
      if (state.kind === 'histograms') {
        const timeline = !snapshotOnly || !state.entropyLoaded;
        const results = await Promise.all(groupRunsByProject(active).map(async group => {
          const specs = group.runs.map(run => ({run:run.name,tag:state.tag,step:to,timeline}));
          const response = await requestAt(group.backend,`/projects/${group.projectId}/histograms`,specs);
          return {runs:group.runs,items:await response.json()};
        }));
        if (!current()) return;
        const series = results.flatMap(group => group.items.map((item,index) => ({
          ...item,run:group.runs[index].name,runKey:runKey(group.runs[index])
        })));
        drawHistogram(state,series);
        if (timeline) {
          state.entropyLoaded = true;
          const entropy = state.entropy;
          entropy.series = series.map(({run,runKey,entropy:points}) => ({run,runKey,points}));
          if (!entropy.dragging && !entropy.wheelTimer) drawEntropy(entropy);
        }
        return;
      }
      const figures = await Promise.all(active.map(async run => {
        const query = new URLSearchParams({run:run.name,tag:state.tag});
        if(to!==undefined) query.set('step',to);
        const response = await fetch(runApi(run,'/image?'+query));
        const figure = create('figure');
        const caption = create('figcaption',response.ok
          ? run.name+' · step '+response.headers.get('x-trendmill-step')
          : run.name+' · No image in range');
        caption.className = 'image-panel-caption';
        caption.dataset.run = runKey(run);
        caption.style.setProperty('--run-color',runColor(runKey(run)));
        if(response.ok){
          const image = create('img');
          image.alt = state.tag + ' from ' + run.name;
          image.dataset.run = runKey(run);
          image.tabIndex = 0;
          image.setAttribute('role','button');
          const expanded = state.expandedImages.has(runKey(run));
          if (expanded) image.classList.add('image-expanded');
          image.setAttribute('aria-expanded',String(expanded));
          image.title = expanded ? 'Click to fit image' : 'Click to view full size';
          image.src = URL.createObjectURL(await response.blob());
          image.onload = image.onerror = () => URL.revokeObjectURL(image.src);
          figure.append(caption,image);
        } else figure.append(caption);
        return figure;
      }));
      if(current()) state.body.replaceChildren(...figures);
      else for(const figure of figures) for(const img of figure.querySelectorAll('img')) URL.revokeObjectURL(img.src);
    }
  } catch(error) {
    if (current()) {
      state.attention?.clear();
      state.body.replaceChildren(create('p',error.message));
    }
  }
}
function ensureScalarGroupRoot() {
  if (scalarGroupRoot?.container.isConnected) return scalarGroupRoot;
  const container = create('div');
  container.className = 'scalar-group-tabs';
  const tablist = create('div');
  tablist.className = 'scalar-group-tablist';
  tablist.setAttribute('role','tablist');
  tablist.setAttribute('aria-label','Scalar groups');
  const panels = create('div');
  panels.className = 'scalar-group-panels';
  container.append(tablist,panels);
  el('panels').append(container);
  scalarGroupRoot = {container,tablist,panels,items:new Map(),active:null};
  return scalarGroupRoot;
}
function activateScalarGroup(root, key) {
  root.active = key;
  for (const [itemKey,item] of root.items) {
    const selected = itemKey === key;
    item.tab.setAttribute('aria-selected',String(selected));
    item.tab.tabIndex = selected ? 0 : -1;
    item.section.hidden = !selected;
  }
}
function panelGroup(parts) {
  const key = parts.join('/');
  if (groups.has(key)) return groups.get(key);
  const scalarOuter = activeKind === 'scalars' && parts.length === 1;
  const section = create(scalarOuter ? 'section' : parts.length ? 'details' : 'div');
  const grid = create('div');
  const children = create('div');
  grid.className = 'panel-grid';
  children.className = 'panel-groups';
  if (parts.length) {
    section.className = scalarOuter ? 'metric-group scalar-group-panel' : 'metric-group';
    section.setAttribute('aria-label', key);
    if (!scalarOuter) disclosure(section,parts.at(-1),'group:' + JSON.stringify([activeKind,key]));
  }
  section.append(grid,children);
  let tab;
  if (scalarOuter) {
    const root = ensureScalarGroupRoot();
    const id = ++scalarGroupSequence;
    tab = create('button',parts[0]);
    tab.type = 'button';
    tab.className = 'scalar-group-tab';
    tab.id = 'scalar-group-tab-'+id;
    tab.setAttribute('role','tab');
    section.id = 'scalar-group-panel-'+id;
    section.setAttribute('role','tabpanel');
    section.setAttribute('aria-labelledby',tab.id);
    tab.setAttribute('aria-controls',section.id);
    tab.onclick = () => activateScalarGroup(root,key);
    tab.onkeydown = event => {
      if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
      event.preventDefault();
      const keys = [...root.items.keys()];
      const index = keys.indexOf(key);
      const next = event.key === 'Home' ? keys[0] : event.key === 'End' ? keys.at(-1)
        : keys[(index+(event.key === 'ArrowRight' ? 1 : -1)+keys.length)%keys.length];
      activateScalarGroup(root,next);
      root.items.get(next).tab.focus();
    };
    root.tablist.append(tab);
    root.panels.append(section);
    root.items.set(key,{tab,section});
    if (root.active === null) activateScalarGroup(root,key);
    else activateScalarGroup(root,root.active);
  }
  const container = parts.length > 1 ? panelGroup(parts.slice(0,-1)).children
    : scalarOuter ? undefined : el('panels');
  if (container) container.append(section);
  const group = {section, grid, children,tab};
  groups.set(key, group);
  return group;
}
function pruneGroups() {
  for (const [key,group] of [...groups].reverse()) {
    if (!group.grid.childElementCount && !group.children.childElementCount) {
      group.section.remove();
      group.tab?.remove();
      scalarGroupRoot?.items.delete(key);
      groups.delete(key);
    }
  }
  if (scalarGroupRoot) {
    if (!scalarGroupRoot.items.size) {
      scalarGroupRoot.container.remove();
      scalarGroupRoot = undefined;
    } else if (!scalarGroupRoot.items.has(scalarGroupRoot.active)) {
      activateScalarGroup(scalarGroupRoot,scalarGroupRoot.items.keys().next().value);
    }
  }
}
function selectInitialPanels() {
  for (const kind of metricKinds) {
    if (settings.initialized.includes(kind)) continue;
    const available = runs.filter(run => !settings.off.includes(runKey(run)))
      .flatMap(run => run[kind] ?? []);
    if (!available.length) continue;
    if (!settings.panels.some(key => JSON.parse(key)[0] === kind)) {
      settings.panels.push(JSON.stringify([kind,available[0]]));
    }
    settings.initialized.push(kind);
    save();
  }
}
function removePanel(state) {
  clearTimeout(state.wheelTimer);
  clearTimeout(state.entropy?.wheelTimer);
  state.resizeObserver?.disconnect();
  state.tooltip?.remove();
  state.card.remove();
}
function pruneScalarCache() {
  const tags = new Set(settings.panels.filter(key => JSON.parse(key)[0] === 'scalars')
    .map(key => JSON.parse(key)[1]));
  const enabledRuns = new Set(runs.filter(run => !settings.off.includes(runKey(run))).map(run => runKey(run)));
  for (const key of scalarCache.keys()) {
    const [run,tag] = JSON.parse(key);
    if (!tags.has(tag) || !enabledRuns.has(run)) scalarCache.delete(key);
  }
}
function updatePanels() {
  pruneScalarCache();
  const selected = settings.panels.filter(key => JSON.parse(key)[0] === activeKind);
  for(const [key,value] of panels) if(!selected.includes(key)){removePanel(value);panels.delete(key);}
  pruneGroups();
  el('panels').querySelector('.empty')?.remove();
  if (!selected.length) {
    const empty=create('p',project ? 'Select ' + metricTypes[activeKind].toLowerCase() + ' to open panels.' : 'Choose a project or open Manage projects.');
    empty.className='empty';el('panels').append(empty);
  }
  for(const key of selected){
    if(!panels.has(key))panels.set(key,panel(key));
    refreshPanel(panels.get(key));
  }
}
async function refreshCatalog() {
  const version = generation;
  if(!project)return;
  try {
    const entry = projects.find(item => item.id === project);
    const catalogs = await Promise.all(entry.sources.map(async ({host,path}) => {
      try {
        const registered = await (await requestAt(host,'/projects')).json();
        const selected = registered.find(item => item.path === path)
          ?? await (await requestAt(host,'/projects',{path})).json();
        return {
          host,
          projectId:String(selected.id),
          catalog:await (await requestAt(host,`/projects/${selected.id}/catalog`)).json()
        };
      } catch(error) {
        return {host,path,error:error.message};
      }
    }));
    if(version!==generation)return;
    const uniqueCatalogs = new Map(catalogs.filter(source => source.catalog)
      .map(source => [JSON.stringify([source.host,source.projectId]),source]));
    const failures = catalogs.filter(source => source.error);
    runs = [...uniqueCatalogs.values()].flatMap(source => (source.catalog?.runs ?? []).map(run => ({
      ...run,
      backend:source.host,
      projectId:source.projectId,
      host:new URL(source.host).host,
      key:JSON.stringify([source.host,source.projectId,run.name])
    })));
    let migrated = false;
    const [legacyHost,legacyId] = entry.legacyView ?? [];
    for (const run of runs.filter(item => item.backend === legacyHost && item.projectId === legacyId)) {
      const key = runKey(run);
      if (settings.off.includes(run.name)) {
        settings.off = settings.off.filter(item => item !== run.name);
        if (!settings.off.includes(key)) settings.off.push(key);
        migrated = true;
      }
      const oldPaletteIndex = settings.paletteRuns.indexOf(run.name);
      if (oldPaletteIndex !== -1) {
        settings.paletteRuns.splice(oldPaletteIndex,1,key);
        migrated = true;
      }
      if (Object.hasOwn(settings.runColors,run.name) && !Object.hasOwn(settings.runColors,key)) {
        settings.runColors[key] = settings.runColors[run.name];
        delete settings.runColors[run.name];
        migrated = true;
      }
    }
    if (migrated) save();
    const signature=JSON.stringify(runs);
    const known = new Set(settings.paletteRuns);
    const added = runs.map(run => runKey(run)).filter(key => !known.has(key));
    if (added.length) { settings.paletteRuns.push(...added); save(); }
    selectInitialPanels();
    if(signature!==catalogSignature){catalogSignature=signature;renderTrees();}
    status([
      ...failures.map(source => new URL(source.host).host+' · '+source.path+' · '+source.error),
      ...runs.flatMap(run=>run.errors.map(error=>run.host+' · '+run.name+' · '+error))
    ].join(' | '));
    updatePanels();
  } catch(error){if(version===generation)status(error.message);}
}
function chooseProject(id) {
  clearTimeout(smoothingTimer);
  generation++; project=id; catalogSignature=''; runs=[]; scalarCache.clear();
  updateDocumentTitle();
  const legacyView = projects?.find(entry => entry.id === id)?.legacyView;
  const saved = storage(projectKey(), legacyView ? storage('trendmill.view.' + JSON.stringify(legacyView), {}) : {});
  settings = {
    off: Array.isArray(saved?.off) ? saved.off : [],
    panels: Array.isArray(saved?.panels) ? saved.panels.filter(key => {
      try {
        const [kind, tag] = JSON.parse(key);
        return metricKinds.includes(kind) && typeof tag === 'string';
      } catch { return false; }
    }) : [],
    initialized: Array.isArray(saved?.initialized) ? saved.initialized : [],
    collapsed: Array.isArray(saved?.collapsed) ? saved.collapsed : [],
    paletteRuns: Array.isArray(saved?.paletteRuns) ? saved.paletteRuns : [],
    runColors: Object.fromEntries(Object.entries(saved?.runColors ?? {}).filter(([,color]) =>
      typeof color === 'string' && /^#[0-9a-f]{6}$/i.test(color))),
    resolution: saved?.resolution === 'raw' ? 'raw' : 'auto',
    smoothing: Number.isInteger(saved?.smoothing) ? Math.max(0,Math.min(50,saved.smoothing)) : 0,
    showMinMax: saved?.showMinMax !== false
  };
  el('resolution').value = settings.resolution;
  el('resolution').disabled = !id;
  el('smoothing').value = settings.smoothing;
  el('smoothing').disabled = !id;
  el('showMinMax').checked = settings.showMinMax;
  el('showMinMax').disabled = !id;
  remember('trendmill.activeProject', id);
  for(const state of panels.values())removePanel(state);
  panels.clear(); pruneGroups(); renderTrees(); updatePanels(); refreshCatalog();
}
function showProjects(preferred) {
  const selected = projects.some(entry => entry.id === preferred) ? preferred : projects[0]?.id ?? '';
  options('project',projects.length ? projects.map(entry => [entry.id,entry.name]) : [['','No projects configured']],selected);
  el('project').disabled = !projects.length;
  status('');
  chooseProject(selected);
}
async function loadProjects() {
  const preferred = storage('trendmill.activeProject', '');
  if (Array.isArray(projects)) return showProjects(preferred);
  const savedHosts = storage('trendmill.backends', []);
  const hosts = [...new Set([localBackend,...(Array.isArray(savedHosts) ? savedHosts : [])])]
    .filter(host => typeof host === 'string' && /^https?:\/\//.test(host));
  const selectedHost = storage('trendmill.backend', localBackend);
  const groups = new Map();
  const lists = await Promise.all(hosts.map(async host => {
    try {
      return {host,entries:await (await requestAt(host,'/projects')).json()};
    } catch {
      return {host,entries:[]};
    }
  }));
  let legacyPreferred;
  for (const {host,entries} of lists) {
    for (const {id,path} of entries) {
      const name = projectBaseName(path);
      // Keep directories with the same name on a single host individually selectable.
      const matches = groups.get(name) ?? [];
      let entry = matches.find(item => !item.sources.some(source => source.host === host));
      if (!entry) {
        entry = {id:JSON.stringify([host,path]),name,sources:[],legacyView:[host,String(id)]};
        matches.push(entry);
        groups.set(name,matches);
      }
      entry.sources.push({host,path});
      if (host === selectedHost) {
        entry.legacyView = [host,String(id)];
        if (String(id) === storage('trendmill.project.' + host, '')) legacyPreferred = entry.id;
      }
    }
  }
  projects = [...groups.values()].flat();
  showProjects(preferred || legacyPreferred);
}
function projectField(label,value,placeholder) {
  const field = create('input');
  field.value = value;
  field.placeholder = placeholder;
  field.required = true;
  const wrapper = create('label',label);
  wrapper.append(field);
  return {field,wrapper};
}
function projectButton(label,action) {
  const button = create('button',label);
  button.type = 'button';
  button.onclick = action;
  return button;
}
function renderProjectDraft(focus) {
  const sections = projectDraft.map((entry,index) => {
    const section = create('fieldset');
    const name = projectField('Project name',entry.name,'Training runs');
    name.field.oninput = () => { entry.name = name.field.value; };
    if (focus === entry) name.field.dataset.focus = '';
    section.append(create('legend','Project ' + (index + 1)),name.wrapper);
    entry.sources.forEach(source => {
      const row = create('div');
      row.className = 'project-source';
      const host = projectField('Host URL',source.host,'http://host:7272');
      const path = projectField('Directory on host',source.path,'/path/to/project');
      if (focus === source) path.field.dataset.focus = '';
      host.field.oninput = () => { source.host = host.field.value; };
      path.field.oninput = () => { source.path = path.field.value; };
      const remove = projectButton('Remove source',() => {
        entry.sources.splice(entry.sources.indexOf(source),1);
        renderProjectDraft();
      });
      remove.disabled = entry.sources.length === 1;
      row.append(host.wrapper,path.wrapper,remove);
      section.append(row);
    });
    section.append(projectButton('Add source',() => {
      const source = {host:localBackend,path:''};
      entry.sources.push(source);
      renderProjectDraft(source);
    }),projectButton('Remove project',() => {
      projectDraft.splice(index,1);
      renderProjectDraft();
    }));
    return section;
  });
  el('projectDraft').replaceChildren(...sections);
  el('projectDraft').querySelector('[data-focus]')?.focus();
}
el('project').onchange = event => { status(''); chooseProject(event.target.value); };
el('manageProjects').onclick = () => {
  projectDraft = structuredClone(projects);
  el('projectConfigError').textContent = '';
  renderProjectDraft();
  el('projectConfig').showModal();
};
el('addProject').onclick = () => {
  const entry = {id:crypto.getRandomValues(new Uint32Array(4)).join('-'),name:'',sources:[{host:localBackend,path:''}]};
  projectDraft.push(entry);
  renderProjectDraft(entry);
};
el('cancelProjects').onclick = () => el('projectConfig').close();
el('projectConfigForm').onsubmit = event => {
  event.preventDefault();
  try {
    const next = projectDraft.map(entry => {
      const name = entry.name.trim();
      if (!name) throw Error('Enter a project name.');
      const sources = entry.sources.map(source => {
        const hostError = 'Enter an HTTP or HTTPS host URL without a path.';
        let url;
        try { url = new URL(source.host.trim()); } catch { throw Error(hostError); }
        if (!['http:','https:'].includes(url.protocol) || url.username || url.password
            || url.pathname !== '/' || url.search || url.hash) {
          throw Error(hostError);
        }
        const path = source.path.trim();
        if (!path) throw Error('Enter a directory for each host.');
        return {host:url.origin,path};
      });
      const distinct = new Map(sources.map(source => [JSON.stringify([source.host,source.path]),source]));
      return {...entry,name,sources:[...distinct.values()]};
    });
    try {
      localStorage.setItem(configuredProjectsKey,JSON.stringify(next));
    } catch {
      throw Error('Browser storage is unavailable. Project changes could not be saved.');
    }
    projects = next;
    el('projectConfig').close();
    showProjects(project);
  } catch(error) {
    el('projectConfigError').textContent = error.message;
  }
};
el('resolution').onchange = event => {
  settings.resolution = event.target.value;
  save();
  updatePanels();
};
el('smoothing').oninput = event => {
  settings.smoothing = event.target.valueAsNumber;
  clearTimeout(smoothingTimer);
  smoothingTimer = setTimeout(() => {
    for (const state of panels.values()) if (state.kind === 'scalars') state.rebuildScalar?.();
  },120);
};
el('smoothing').onchange = save;
el('showMinMax').onchange = event => {
  settings.showMinMax = event.target.checked;
  save();
  for (const state of panels.values()) if (state.kind === 'scalars') state.redraw?.();
};
function chooseTab(kind) {
  activeKind = kind;
  el('panels').dataset.kind = kind;
  el('resolutionControl').hidden = kind !== 'scalars';
  for (const type of primaryKinds) {
    const tab = el(type + 'Tab');
    tab.setAttribute('aria-selected', String(type === kind));
    tab.tabIndex = type === kind ? 0 : -1;
  }
  const primary = primaryKinds.includes(kind);
  el('moreTabs').value = primary ? '' : kind;
  el('metricView').setAttribute('aria-labelledby',primary ? kind+'Tab' : 'metricHeading');
  el('metricHeading').textContent = metricTypes[kind];
  el('metrics').replaceChildren();
  renderTrees();
  updatePanels();
}
for (const kind of primaryKinds) {
  const tab = el(kind + 'Tab');
  tab.onclick = () => chooseTab(kind);
  tab.onkeydown = event => {
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 'scalars' : event.key === 'End' ? 'images'
      : kind === 'scalars' ? 'images' : 'scalars';
    chooseTab(next);
    el(next+'Tab').focus();
  };
}
el('moreTabs').onchange = event => chooseTab(event.target.value);
loadProjects().finally(() => { el('manageProjects').disabled = false; });
async function refreshDashboard() {
  const button = el('refreshDashboard');
  if (button.disabled) return;
  clearTimeout(smoothingTimer);
  scalarCache.clear();
  for (const state of panels.values()) state.version++;
  button.disabled = true;
  try { await refreshCatalog(); }
  finally { button.disabled = false; }
}
el('refreshDashboard').onclick = refreshDashboard;
document.addEventListener('keydown',event => {
  const target = event.target;
  if (event.key === 'Tab' && !event.ctrlKey && !event.metaKey && !event.altKey
      && scalarGroupRoot?.container.isConnected && scalarGroupRoot.items.size > 1
      && !el('runColorPicker').open && !el('projectConfig').open) {
    event.preventDefault();
    const keys = [...scalarGroupRoot.items.keys()];
    const index = keys.indexOf(scalarGroupRoot.active);
    const next = keys[(index+(event.shiftKey ? -1 : 1)+keys.length)%keys.length];
    activateScalarGroup(scalarGroupRoot,next);
    return;
  }
  const key = event.key.toLowerCase();
  if (!['r','s','i'].includes(key) || event.ctrlKey || event.metaKey || event.altKey
      || !(target instanceof Element) || target.isContentEditable || target.closest('input,textarea,select')
      || el('runColorPicker').open || el('projectConfig').open) return;
  event.preventDefault();
  if (key === 'r') refreshDashboard();
  else chooseTab(key === 's' ? 'scalars' : 'images');
});

let liveRun;
let liveRequest;
let liveTimer;
function stopLive() {
  clearTimeout(liveTimer);
  liveRequest?.abort();
  liveRequest = undefined;
}
async function refreshLive() {
  stopLive();
  if (!el('liveDialog').open || document.visibilityState !== 'visible') return;
  const stream = el('liveStream').value.trim();
  if (!stream) return;
  const controller = new AbortController();
  liveRequest = controller;
  const query = new URLSearchParams({run: liveRun.name, stream});
  try {
    const response = await fetch(runApi(liveRun,'/live?' + query), {
      method:'POST', signal:controller.signal
    });
    if (!response.ok) throw new Error('Live preview unavailable');
    const frame = response.status === 204 ? null : await response.json();
    if (controller.signal.aborted) return;
    el('liveStatus').textContent = frame ? 'Step ' + frame.step : 'Waiting for a training preview';
    const tiles = frame ? frame.images.map(item => {
      const tile = create('figure');
      const image = create('img');
      image.src = 'data:image/jpeg;base64,' + item.jpeg;
      image.alt = item.tag;
      tile.append(image,create('figcaption',item.tag));
      return tile;
    }) : [];
    const tensors = frame ? frame.tensors.map(item => {
      const block = create('section');
      block.append(create('h3',item.tag),
        create('pre',item.dtype + ' [' + item.shape.join(', ') + ']\n' + item.values.join(', ')));
      return block;
    }) : [];
    el('liveImages').replaceChildren(...tiles);
    el('liveTensors').replaceChildren(...tensors);
  } catch {
    if (!controller.signal.aborted) el('liveStatus').textContent = 'Live preview unavailable';
  } finally {
    if (!controller.signal.aborted) liveTimer = setTimeout(refreshLive,1000);
  }
}
function openLive(run) {
  if (!run) return;
  liveRun = run;
  el('liveTitle').textContent = 'Live · ' + runLabel(run);
  el('liveDialog').showModal();
  resetLive();
}
function resetLive() {
  el('liveImages').replaceChildren();
  el('liveTensors').replaceChildren();
  el('liveStatus').textContent = 'Waiting for a training preview';
  refreshLive();
}
el('liveDialog').addEventListener('close',stopLive);
el('liveStream').addEventListener('change',resetLive);
document.addEventListener('visibilitychange',refreshLive);
window.addEventListener('pagehide',stopLive);
window.addEventListener('pageshow',refreshLive);
