// Snapshots contain a length-prefixed JSON header, PNGs, then uint8 matrices.
export async function fetchAttention(url, cached) {
  const previous = cached?.url === url ? cached : undefined;
  const headers = previous?.etag ? {'If-None-Match':previous.etag} : {};
  const response = await fetch(url,{headers,cache:'no-store',signal:AbortSignal.timeout(8000)});
  if (response.status === 304 && previous) return previous;
  if (response.status === 404) return previous && !previous.sides ? previous : {url};
  if (!response.ok) throw Error(await response.text() || response.statusText);
  const buffer = await response.arrayBuffer();
  const headerEnd = 4+new DataView(buffer).getUint32(0,true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,headerEnd-4)));
  let offset = headerEnd;
  const sides = (header.sides ?? [{grid:header.layout,image_lengths:header.image_lengths}]).map(side => {
    const {width,height,cell_width,cell_height} = side.grid;
    const images = side.image_lengths.map(length => {
      const image = new Blob([new Uint8Array(buffer,offset,length)],{type:'image/png'});
      offset += length;
      return image;
    });
    const columns = width/cell_width, rows = height/cell_height;
    return {...side.grid,images,columns,rows,cells:columns*rows};
  });
  const layers = (header.layers ?? [{
    name:'Attention', mode:'self', heads:header.layout.heads,
    matrices:[{transforms:header.transforms,length:buffer.byteLength-offset},null]
  }]).map(layer => ({
    ...layer,
    matrices:layer.matrices.map(matrix => {
      if (!matrix) return null;
      const weights = new Uint8Array(buffer,offset,matrix.length);
      offset += matrix.length;
      return {transforms:matrix.transforms,weights};
    })
  }));
  if (offset !== buffer.byteLength) throw Error('Attention snapshot is incomplete.');
  return {url,etag:response.headers.get('etag'),step:header.step,sides,layers};
}

const inferno = [
  [0,0,4],[27,12,65],[74,12,107],[120,28,109],[165,44,96],
  [207,68,70],[237,105,37],[251,155,6],[247,209,61],[252,255,164]
];

function heatColor(value) {
  const index = Math.max(0,Math.min(1,value))*(inferno.length-1);
  const start = inferno[Math.floor(index)], end = inferno[Math.ceil(index)];
  return 'rgb('+start.map((channel,i) => Math.round(channel+(end[i]-channel)*(index%1))).join(',')+')';
}

function decodeRow(matrix, imageIndex, heads, queries, keys, query, selectedHead) {
  const values = new Float64Array(keys);
  const first = selectedHead < 0 ? 0 : selectedHead;
  const limit = selectedHead < 0 ? heads : selectedHead+1;
  for (let head = first; head < limit; head++) {
    const plane = imageIndex*heads+head;
    const {min,max} = matrix.transforms[plane];
    const scale = (max-min)/255;
    const offset = (plane*queries+query)*keys;
    for (let key = 0; key < keys; key++) values[key] += min+matrix.weights[offset+key]*scale;
  }
  if (limit-first > 1) for (let key = 0; key < keys; key++) values[key] /= limit-first;
  return values;
}

function attentionRow(batch, layer, imageIndex, side, query, head) {
  const {sides} = batch;
  if (layer.mode === 'joint') {
    const left = sides[0].cells, total = left+sides[1].cells;
    const weights = decodeRow(layer.matrices[0],imageIndex,layer.heads,total,total,
      query+(side === 0 ? 0 : left),head);
    return {weights,overlays:[weights.subarray(0,left),weights.subarray(left)]};
  }
  const matrix = layer.matrices[side];
  if (!matrix) return null;
  const target = layer.mode === 'cross' ? 1-side : side;
  const weights = decodeRow(matrix,imageIndex,layer.heads,sides[side].cells,
    sides[target].cells,query,head);
  const overlays = [];
  overlays[target] = weights;
  return {weights,overlays};
}

function rowStats(values) {
  let min = Infinity, max = -Infinity, total = 0;
  for (const value of values) {
    min = Math.min(min,value);
    max = Math.max(max,value);
    total += Math.max(0,value);
  }
  let entropy;
  if (total > 0) {
    let sum = 0;
    for (const value of values) {
      const probability = value/total;
      if (probability > 0) sum -= probability*Math.log(probability);
    }
    entropy = values.length === 1 ? 0 : Math.min(1,Math.max(0,sum/Math.log(values.length)));
  }
  return {min,max,entropy};
}

function makeTile(side, sideIndex, imageIndex, paired, onQuery) {
  const {width,height,cell_width,cell_height,columns,rows} = side;
  const wrapper = document.createElement('div');
  wrapper.className = 'attention-tile';
  const image = document.createElement('img');
  image.width = width;
  image.height = height;
  image.alt = (paired ? (sideIndex === 0 ? 'Left' : 'Right')+' attention image ' : 'Attention image ')+(imageIndex+1);
  const source = URL.createObjectURL(side.images[imageIndex]);
  image.onload = image.onerror = () => URL.revokeObjectURL(source);
  image.src = source;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.setAttribute('aria-label',image.alt+'. Hover a cell to inspect its attention weights.');
  canvas.tabIndex = 0;
  wrapper.append(image,canvas);
  const ctx = canvas.getContext('2d');

  function paint(weights, stats, query) {
    ctx.clearRect(0,0,width,height);
    if (weights) {
      const {min,max} = stats;
      ctx.globalAlpha = .64;
      for (let cell = 0; cell < weights.length; cell++) {
        ctx.fillStyle = heatColor(max === min ? 0 : (weights[cell]-min)/(max-min));
        ctx.fillRect((cell%columns)*cell_width,Math.floor(cell/columns)*cell_height,cell_width,cell_height);
      }
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = 'rgba(128,128,128,.1)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = cell_width; x < width; x += cell_width) {
      ctx.moveTo(x+.5,0); ctx.lineTo(x+.5,height);
    }
    for (let y = cell_height; y < height; y += cell_height) {
      ctx.moveTo(0,y+.5); ctx.lineTo(width,y+.5);
    }
    ctx.stroke();
    if (query !== undefined) {
      ctx.strokeStyle = '#fff';
      ctx.strokeRect((query%columns)*cell_width+.5,Math.floor(query/columns)*cell_height+.5,cell_width-1,cell_height-1);
    }
  }

  let query;
  const select = next => {
    if (query === next) return;
    query = next;
    onQuery({source:canvas,imageIndex,side:sideIndex,query});
  };
  canvas.onpointermove = event => {
    const bounds = canvas.getBoundingClientRect();
    const column = Math.max(0,Math.min(columns-1,Math.floor((event.clientX-bounds.left)/bounds.width*columns)));
    const row = Math.max(0,Math.min(rows-1,Math.floor((event.clientY-bounds.top)/bounds.height*rows)));
    select(row*columns+column);
  };
  canvas.onpointerleave = canvas.onblur = () => select(undefined);
  canvas.onkeydown = event => {
    const offsets = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-columns,ArrowDown:columns};
    if (!Object.hasOwn(offsets,event.key)) return;
    event.preventDefault();
    select(query === undefined ? 0 : Math.max(0,Math.min(columns*rows-1,query+offsets[event.key])));
  };
  paint();
  return {wrapper,paint};
}

function makeSet(batch, layer, imageIndex, selectedHead, onQuery) {
  const wrapper = document.createElement('div');
  wrapper.className = 'attention-set';
  const stats = document.createElement('output');
  stats.className = 'attention-stats';
  stats.setAttribute('popover','manual');
  const tiles = batch.sides.map((side,index) => makeTile(
    side,index,imageIndex,batch.sides.length === 2,onQuery
  ));
  wrapper.append(...tiles.map(tile => tile.wrapper),stats);
  let focused;

  function positionStats() {
    const anchor = focused && tiles[focused.side].wrapper.getBoundingClientRect();
    const strip = anchor && wrapper.closest('.attention-grid').getBoundingClientRect();
    if (!anchor || anchor.right <= Math.max(0,strip.left)
        || anchor.left >= Math.min(innerWidth,strip.right)
        || anchor.bottom <= 0 || anchor.top >= innerHeight) {
      if (stats.matches(':popover-open')) stats.hidePopover();
      return;
    }
    if (!stats.matches(':popover-open')) stats.showPopover();
    const margin = 6;
    const left = Math.max(anchor.left,strip.left);
    stats.style.left = Math.max(margin,Math.min(left,innerWidth-stats.offsetWidth-margin))+'px';
    const above = anchor.top-stats.offsetHeight-margin;
    stats.style.top = (above >= margin ? above : anchor.bottom+margin)+'px';
  }

  function render(hover) {
    focused = hover;
    const row = hover && attentionRow(batch,layer,imageIndex,hover.side,hover.query,selectedHead());
    const values = row && rowStats(row.weights);
    tiles.forEach((tile,index) => tile.paint(row?.overlays[index],values,hover?.side === index ? hover.query : undefined));
    if (hover) {
      stats.textContent = values
        ? 'Entropy '+(values.entropy?.toFixed(3) ?? '—')+' · Min '+values.min.toPrecision(3)+' · Max '+values.max.toPrecision(3)
        : 'No attention in this direction';
    }
    positionStats();
  }
  return {wrapper,render,positionStats};
}

const modeLabel = {self:'Self',cross:'Cross',joint:'Joint'};

function renderLayer(batch, layer, run, selectedHeads, onQuery) {
  const section = document.createElement('section');
  section.className = 'attention-layer';
  const heading = document.createElement('h4');
  heading.textContent = layer.name === 'Attention' ? modeLabel[layer.mode]+' attention' : layer.name+' · '+modeLabel[layer.mode];
  const selector = document.createElement('select');
  const key = JSON.stringify([run,layer.name]);
  selector.setAttribute('aria-label',batch.layers.length === 1
    ? 'Attention head for '+run : 'Attention head for '+layer.name+' in '+run);
  selector.append(new Option('Average across heads','-1'));
  for (let head = 0; head < layer.heads; head++) selector.append(new Option('Head '+(head+1),String(head)));
  const selected = selectedHeads.get(key) ?? -1;
  selector.value = String(selected < layer.heads ? selected : -1);
  const grid = document.createElement('div');
  grid.className = 'attention-grid';
  const count = batch.sides[0].images.length;
  const columns = batch.layers.length > 1 ? count : Math.min(8,Math.ceil(Math.sqrt(count)));
  grid.style.setProperty('--attention-columns',columns);
  grid.style.setProperty('--attention-tile-width',(batch.sides.reduce((width,side) => width+side.width,0)
    +(batch.sides.length-1)*8)+'px');
  const tiles = batch.sides[0].images.map((_,index) =>
    makeSet(batch,layer,index,() => Number(selector.value),onQuery)
  );
  grid.append(...tiles.map(item => item.wrapper));
  let active;
  const setHover = hover => {
    if (active && active.imageIndex !== hover?.imageIndex) tiles[active.imageIndex].render();
    active = hover;
    if (active) tiles[active.imageIndex].render(active);
  };
  selector.onchange = () => {
    selectedHeads.set(key,Number(selector.value));
    if (active) tiles[active.imageIndex].render(active);
  };
  section.append(heading,selector,grid);
  return {
    section, grid, setHover,
    positionStats: () => { if (active) tiles[active.imageIndex].positionStats(); }
  };
}

export function renderAttention(body, results, selectedHeads) {
  body.replaceChildren(...results.map(({run,batch}) => {
    const group = document.createElement('section');
    group.className = 'attention-run';
    const title = document.createElement('h3');
    title.textContent = run+(batch.sides ? ' · step '+batch.step.toLocaleString() : ' · No attention in range');
    group.append(title);
    if (!batch.sides) return group;
    let active;
    const onQuery = hover => {
      if (hover.query === undefined) {
        if (active?.source !== hover.source) return;
        active = undefined;
      } else {
        active = hover;
      }
      for (const layer of layers) layer.setHover(active);
    };
    const layers = batch.layers.map(layer => renderLayer(batch,layer,run,selectedHeads,onQuery));
    for (const layer of layers) {
      layer.grid.onscroll = () => {
        const offset = layer.grid.scrollLeft;
        for (const sibling of layers) {
          if (sibling.grid.scrollLeft !== offset) sibling.grid.scrollLeft = offset;
          sibling.positionStats();
        }
      };
    }
    group.append(...layers.map(layer => layer.section));
    return group;
  }));
}
