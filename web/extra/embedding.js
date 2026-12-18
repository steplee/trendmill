const palette = [
  '#77d6c2','#ffad7a','#9eafff','#f19dbc','#e8d86e','#74bde8',
  '#a5d47a','#e77c72','#be91e5','#e59a3e','#5db7b7','#d2a393'
];

const element = (tag, text) => Object.assign(document.createElement(tag),
  text === undefined ? {} : {textContent:text});

function colorFor(value) {
  const text = String(value);
  let hash = 2166136261;
  for (let i = 0; i < text.length; i++) hash = Math.imul(hash ^ text.charCodeAt(i), 16777619);
  return palette[(hash >>> 0) % palette.length];
}

function categoricalFields(items) {
  const fields = new Set();
  for (const {snapshot} of items) for (const point of snapshot.points) {
    for (const [key,value] of Object.entries(point.metadata ?? {})) {
      if (typeof value === 'string' || typeof value === 'boolean' || key === 'class') fields.add(key);
    }
  }
  return [...fields].sort((a,b) => a.localeCompare(b));
}

function renderMap(container, item, colorField) {
  const section = element('section');
  section.className = 'embedding-run';
  const heading = element('h3',`${item.run} · step ${Number(item.step).toLocaleString()}`);
  const frame = element('div');
  frame.className = 'embedding-frame';
  const canvas = element('canvas');
  canvas.className = 'embedding-map';
  canvas.setAttribute('aria-label',`UMAP of ${item.run} at step ${item.step}. Drag to zoom. Alt-drag to pan. Alt-scroll to zoom. Double-click to reset.`);
  canvas.tabIndex = 0;
  const zoomBox = element('div');
  zoomBox.className = 'embedding-zoom-box';
  zoomBox.hidden = true;
  const tooltip = element('div');
  tooltip.className = 'embedding-tooltip';
  tooltip.hidden = true;
  frame.append(canvas,zoomBox,tooltip);
  section.append(heading,frame);
  container.append(section);

  const points = item.snapshot.points;
  const byId = new Map(points.map(point => [point.id,point]));
  let positions = [];
  let view;
  let geometry;
  const draw = () => {
    const width = frame.clientWidth || 640;
    const height = 360;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.style.height = `${height}px`;
    const context = canvas.getContext('2d');
    context.scale(scale,scale);
    context.clearRect(0,0,width,height);
    const xs = points.map(point => point.x), ys = points.map(point => point.y);
    let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    if (minX === maxX) { minX -= 1; maxX += 1; }
    if (minY === maxY) { minY -= 1; maxY += 1; }
    const xPadding = (maxX-minX)*0.05, yPadding = (maxY-minY)*0.05;
    const x0 = view?.x0 ?? minX-xPadding, x1 = view?.x1 ?? maxX+xPadding;
    const y0 = view?.y0 ?? minY-yPadding, y1 = view?.y1 ?? maxY+yPadding;
    const margin = 20;
    geometry = {width,height,left:margin,right:width-margin,top:margin,bottom:height-margin,x0,x1,y0,y1};
    const x = value => geometry.left + (value-x0)/(x1-x0)*(geometry.right-geometry.left);
    const y = value => geometry.bottom-(value-y0)/(y1-y0)*(geometry.bottom-geometry.top);
    positions = points.map(point => ({point,x:x(point.x),y:y(point.y)}));
    const positionsById = new Map(positions.map(position => [position.point.id,position]));
    context.lineWidth = 1;
    context.strokeStyle = 'rgba(235,238,239,0.25)';
    for (const pair of item.snapshot.pairs) {
      const a = positionsById.get(pair[0]);
      const b = positionsById.get(pair[1]);
      if (!a || !b) continue;
      context.beginPath(); context.moveTo(a.x,a.y); context.lineTo(b.x,b.y); context.stroke();
    }
    for (const {point,x:cx,y:cy} of positions) {
      const value = colorField ? point.metadata?.[colorField] : null;
      context.globalAlpha = point.has_image ? 1 : 0.75;
      context.fillStyle = value === null || value === undefined ? '#c4c9cb' : colorFor(value);
      context.beginPath(); context.arc(cx,cy,5,0,Math.PI*2); context.fill();
    }
    context.globalAlpha = 1;
  };
  const observer = new ResizeObserver(draw);
  observer.observe(frame);
  section.embeddingObserver = observer;
  draw();

  let hovered, drag;
  const pointer = (event, frame=geometry) => {
    const bounds = canvas.getBoundingClientRect();
    return {
      x:(event.clientX-bounds.left)*frame.width/bounds.width,
      y:(event.clientY-bounds.top)*frame.height/bounds.height,
    };
  };
  const inPlot = (point,frame) => point.x >= frame.left && point.x <= frame.right
    && point.y >= frame.top && point.y <= frame.bottom;
  const clamp = (point,frame) => ({
    x:Math.max(frame.left,Math.min(frame.right,point.x)),
    y:Math.max(frame.top,Math.min(frame.bottom,point.y)),
  });
  const xAt = (px,frame) => frame.x0+(px-frame.left)/(frame.right-frame.left)*(frame.x1-frame.x0);
  const yAt = (py,frame) => frame.y0+(frame.bottom-py)/(frame.bottom-frame.top)*(frame.y1-frame.y0);
  const showView = next => {
    if (Object.values(next).every(Number.isFinite) && next.x1 > next.x0 && next.y1 > next.y0) {
      view = next;
      draw();
    }
  };
  const clearDrag = () => {
    drag = undefined;
    zoomBox.hidden = true;
    canvas.style.cursor = '';
  };
  canvas.onpointermove = event => {
    if (drag && event.pointerId === drag.pointer) {
      const {start,frame,pan} = drag;
      const point = pointer(event,frame);
      if (pan) {
        const dx = xAt(start.x,frame)-xAt(point.x,frame);
        const dy = yAt(start.y,frame)-yAt(point.y,frame);
        showView({x0:frame.x0+dx,x1:frame.x1+dx,y0:frame.y0+dy,y1:frame.y1+dy});
      } else {
        const end = clamp(point,frame);
        Object.assign(zoomBox.style,{
          left:`${Math.min(start.x,end.x)}px`,top:`${Math.min(start.y,end.y)}px`,
          width:`${Math.abs(end.x-start.x)}px`,height:`${Math.abs(end.y-start.y)}px`,
        });
        zoomBox.hidden = false;
      }
      tooltip.hidden = true;
      return;
    }
    const {x:px,y:py} = pointer(event);
    let nearest, distance = 13*13;
    for (const position of positions) {
      const dx = position.x-px, dy = position.y-py, d = dx*dx+dy*dy;
      if (d < distance) { distance = d; nearest = position.point; }
    }
    if (!nearest) { hovered = undefined; tooltip.hidden = true; return; }
    if (hovered === nearest.id) {
      const bounds = canvas.getBoundingClientRect();
      tooltip.style.left = `${Math.max(4,Math.min(px+14,bounds.width-245))}px`;
      tooltip.style.top = `${Math.max(4,py+14)}px`;
      return;
    }
    hovered = nearest.id;
    const bounds = canvas.getBoundingClientRect();
    tooltip.replaceChildren();
    tooltip.hidden = false;
    tooltip.style.left = `${Math.max(4,Math.min(px+14,bounds.width-245))}px`;
    tooltip.style.top = `${Math.max(4,py+14)}px`;
    const title = element('strong',nearest.id);
    tooltip.append(title);
    const partnerId = item.snapshot.pairs.find(pair => pair.includes(nearest.id))?.find(id => id !== nearest.id);
    if (partnerId) {
      const partner = byId.get(partnerId);
      tooltip.append(element('div',`Paired with ${partnerId}`));
      if (nearest.pair_distance !== null && nearest.pair_distance !== undefined)
        tooltip.append(element('div',`Feature distance: ${Number(nearest.pair_distance).toPrecision(4)}`));
      if (partner?.has_image) {
        const image = element('img'); image.alt = `Image for ${partnerId}`;
        image.src = imageUrl(item,partnerId); tooltip.append(image);
      }
    }
    if (nearest.has_image) {
      const image = element('img'); image.alt = `Image for ${nearest.id}`;
      image.src = imageUrl(item,nearest.id); tooltip.append(image);
    }
    for (const [key,value] of Object.entries(nearest.metadata ?? {}))
      tooltip.append(element('div',`${key}: ${String(value)}`));
  };
  canvas.onpointerdown = event => {
    if (event.button !== 0 || drag) return;
    const start = pointer(event);
    if (!inPlot(start,geometry)) return;
    canvas.focus({preventScroll:true});
    canvas.setPointerCapture(event.pointerId);
    drag = {start,frame:geometry,pan:event.altKey,pointer:event.pointerId};
    tooltip.hidden = true;
    if (drag.pan) canvas.style.cursor = 'grabbing';
  };
  canvas.onpointerup = event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const {start,frame,pan} = drag;
    const point = pointer(event,frame);
    if (pan) {
      const dx = xAt(start.x,frame)-xAt(point.x,frame);
      const dy = yAt(start.y,frame)-yAt(point.y,frame);
      showView({x0:frame.x0+dx,x1:frame.x1+dx,y0:frame.y0+dy,y1:frame.y1+dy});
    } else {
      const end = clamp(point,frame);
      if (Math.abs(end.x-start.x) >= 5 && Math.abs(end.y-start.y) >= 5) {
        showView({
          x0:xAt(Math.min(start.x,end.x),frame),x1:xAt(Math.max(start.x,end.x),frame),
          y0:yAt(Math.max(start.y,end.y),frame),y1:yAt(Math.min(start.y,end.y),frame),
        });
      }
    }
    clearDrag();
  };
  canvas.onpointercancel = canvas.onlostpointercapture = () => clearDrag();
  canvas.onpointerleave = () => { if (!drag) hovered = undefined; tooltip.hidden = true; };
  canvas.addEventListener('wheel',event => {
    if (!event.altKey || drag) return;
    const point = pointer(event);
    if (!inPlot(point,geometry)) return;
    event.preventDefault();
    const {x0,x1,y0,y1} = geometry;
    const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? geometry.height : 1;
    const factor = Math.exp(Math.max(-1,Math.min(1,event.deltaY*units*0.002)));
    const sx = Math.max(factor,1/(x1-x0));
    const x = xAt(point.x,geometry), y = yAt(point.y,geometry);
    showView({x0:x+(x0-x)*sx,x1:x+(x1-x)*sx,y0:y+(y0-y)*factor,y1:y+(y1-y)*factor});
  },{passive:false});
  const reset = () => { clearDrag(); view = undefined; draw(); tooltip.hidden = true; };
  canvas.ondblclick = event => { if (!event.altKey) reset(); };
  canvas.onkeydown = event => { if (event.key === 'Escape') reset(); };
}

function imageUrl(item, id) {
  const query = new URLSearchParams({run:item.runName,tag:item.tag,step:item.step,id});
  return `${item.backend}/api/v1/projects/${item.projectId}/embedding-image?${query}`;
}

export function renderEmbeddings(container, items) {
  for (const section of container.querySelectorAll('.embedding-run')) section.embeddingObserver?.disconnect();
  container.replaceChildren();
  if (!items.length) {
    container.append(element('p','No embedding snapshots at or before this step.'));
    return;
  }
  const fields = categoricalFields(items);
  const controls = element('label','Color by ');
  const select = element('select');
  for (const field of fields) {
    const option = element('option',field); option.value = field; select.append(option);
  }
  if (fields.includes('class')) select.value = 'class';
  controls.append(select);
  const legend = element('div'); legend.className = 'embedding-legend';
  const maps = element('div'); maps.className = 'embedding-maps';
  container.append(controls,legend,maps);
  const redraw = () => {
    for (const section of maps.querySelectorAll('.embedding-run')) section.embeddingObserver?.disconnect();
    legend.replaceChildren();
    const values = new Set(items.flatMap(item => item.snapshot.points
      .map(point => point.metadata?.[select.value]).filter(value => value !== null && value !== undefined)));
    for (const value of [...values].sort((a,b) => String(a).localeCompare(String(b)))) {
      const swatch = element('span',String(value));
      swatch.className = 'embedding-legend-item';
      swatch.style.setProperty('--embedding-color',colorFor(value));
      legend.append(swatch);
    }
    maps.replaceChildren();
    for (const item of items) renderMap(maps,item,select.value);
  };
  select.onchange = redraw;
  redraw();
}
