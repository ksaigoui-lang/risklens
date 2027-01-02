// Draw in CSS pixels at the device scale. Preserve null warm-up intervals.
function plot(canvas, rows, series, bounds) {
  const w = canvas.clientWidth, h = canvas.clientHeight, scale = devicePixelRatio;
  canvas.width = w*scale;
  canvas.height = h*scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale,scale);
  const values = rows.flatMap(r=>series.map(([k])=>r[k])).filter(Number.isFinite);
  if (!values.length) {
    ctx.fillText('観測数不足',10,30);
    return;
  }
  const [lo,hi] = bounds || [Math.min(...values),Math.max(...values)];
  const x = i=>4+i*(w-76)/(rows.length-1);
  const y = v=>lo===hi ? h/2 : 10+(hi-v)*(h-36)/(hi-lo);
  ctx.font='11px monospace';
  ctx.fillStyle='#848e87';
  for(const t of lo===hi?[0]:[0,.5,1]){
    const v = lo+t*(hi-lo);
    ctx.fillStyle='#1f2621';
    ctx.fillRect(4,y(v),w-76,1);
    ctx.fillStyle='#848e87';
    ctx.fillText(v.toLocaleString('ja',{maximumFractionDigits:2}),w-66,y(v)+4,64);
  }
  ctx.fillText(rows[0].date,4,h-4);
  ctx.fillText(rows.at(-1).date,w-139,h-4);
  const remap = {'#6d5ce7':'#2ec976','#5544c4':'#2ec976','#be2d3c':'#ef5350'};
  for(const [key,color] of series){
    ctx.beginPath();
    ctx.strokeStyle=remap[color]||color;
    ctx.lineWidth=1.7;
    rows.forEach((r,i)=>{
      if(Number.isFinite(r[key])) ctx.lineTo(x(i),y(r[key]));
    });
    ctx.stroke();
  }
}
