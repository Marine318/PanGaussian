(() => {
  const get = id => document.getElementById(id);
  const canvas = get('cloud-canvas');
  const poster = get('cloud-poster');
  const controls = get('cloud-levels');
  const stage = get('cloud-stage');
  const help = get('cloud-help');
  const defaultHelp = help.textContent;
  const labels = ['Appearance', 'L0 · Coarse', 'L1 · Middle', 'L2 · Fine'];
  const descriptions = {
    'living-room': {
      name: 'Living room', source: 'Replica · Room-0', count: 158893, radius: 1.15, pitch: .60, pointSizes: true,
      notes: ['The coffee table sits between two sofas, with armchairs against the windows.',
        'The sofas, armchairs and coffee table form distinct entities across the room.',
        'The seat cushions and tabletop can be inspected separately from the larger pieces of furniture.',
        'The chair seats, cushions and tabletop carry their own colors at the fine level.']
    },
    typewriter: {
      name: 'Typewriter', count: 70692, radius: 1.65,
      notes: ['The round keys, typebars and roller are visible in the original point colors.',
        'The coarse entity contains the body, roller and keys of the typewriter.',
        'The carriage and typebars begin to separate from the main housing.',
        'At the fine level, the keytops separate from the body and the curved type basket.']
    },
    vehicle: {
      name: 'Toy dozer', count: 36135, radius: 1.95,
      notes: ['The yellow vehicle carries a rabbit in its front bucket.',
        'The vehicle and its passenger share a coarse entity.',
        'The rabbit separates from the vehicle. The wheels and tracks appear beneath the chassis.',
        'The bucket, chassis, running gear and parts of the rabbit take on distinct colors.']
    },
    windowsill: {
      name: 'Windowsill', count: 130000, radius: 1.25,
      notes: ['A spatial crop of the studio capture places the typewriter beside the dozer. The viewer samples 130,000 centers from this crop.',
        'The typewriter and the vehicle occupy separate coarse entities on the shelf.',
        'Changing the level reveals structure within both objects in the same view.',
        'Individual keytops and vehicle parts become visible together.']
    }
  };
  const cache = new Map();
  let key = 'living-room', level = 3, cloud = null, yaw = 0, pitch = 0, zoom = 1;
  let scheduled = false, started = false, loadId = 0, drag = null;

  function webglRenderer() {
    const gl = canvas.getContext('webgl', {alpha: false, antialias: true, preserveDrawingBuffer: true});
    if (!gl) return null;
    function compile(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error('Point shader compilation failed');
      return shader;
    }
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, `
      attribute vec3 pos;
      attribute vec3 color;
      attribute float pointRadius;
      uniform vec4 angles;
      uniform vec2 extent;
      uniform float diameter;
      varying vec3 rgb;
      void main() {
        float x = angles.x * pos.x + angles.y * pos.z;
        float z = -angles.y * pos.x + angles.x * pos.z;
        float y = angles.z * pos.y - angles.w * z;
        z = angles.w * pos.y + angles.z * z;
        gl_Position = vec4(x * extent.x, y * extent.y, -z / 15.0, 1.0);
        gl_PointSize = diameter * pointRadius;
        rgb = color * (.84 + .16 * clamp((z + 1.0) / 2.0, 0.0, 1.0));
      }`));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, `
      precision mediump float;
      varying vec3 rgb;
      void main() {
        vec2 d = gl_PointCoord - vec2(.5);
        if (dot(d, d) > .25) discard;
        gl_FragColor = vec4(rgb, 1.0);
      }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('Point shader linking failed');
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(24/255, 33/255, 36/255, 1);
    const position = gl.getAttribLocation(program, 'pos');
    const color = gl.getAttribLocation(program, 'color');
    const radiusAttribute = gl.getAttribLocation(program, 'pointRadius');
    const angles = gl.getUniformLocation(program, 'angles');
    const extent = gl.getUniformLocation(program, 'extent');
    const diameter = gl.getUniformLocation(program, 'diameter');
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(position);
    gl.enableVertexAttribArray(color);
    let previous = null;
    return () => {
      if (previous !== cloud) {
        gl.bufferData(gl.ARRAY_BUFFER, cloud.raw, gl.STATIC_DRAW);
        gl.vertexAttribPointer(position, 3, gl.FLOAT, false, 0, 0);
        if (cloud.sizes) {
          gl.enableVertexAttribArray(radiusAttribute);
          gl.vertexAttribPointer(radiusAttribute, 1, gl.UNSIGNED_BYTE, false, 0, cloud.n * 24);
        } else {
          gl.disableVertexAttribArray(radiusAttribute);
          gl.vertexAttrib1f(radiusAttribute, 1);
        }
        previous = cloud;
      }
      gl.vertexAttribPointer(color, 3, gl.UNSIGNED_BYTE, true, 0, cloud.n * (12 + 3*level));
      gl.uniform4f(angles, Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch));
      gl.uniform2f(extent, .8*zoom*canvas.height/canvas.width, .8*zoom);
      gl.uniform1f(diameter, 2 * (cloud.sizes ? 1/32 : descriptions[key].radius) * canvas.height / 650 * Math.sqrt(zoom));
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.drawArrays(gl.POINTS, 0, cloud.n);
    };
  }
  function softwareRenderer() {
    const ctx = canvas.getContext('2d', {alpha: false});
    if (!ctx) return null;
    let pixels, depth;
    return () => {
      const w = canvas.width, h = canvas.height;
      if (!pixels || pixels.width !== w || pixels.height !== h) {
        pixels = ctx.createImageData(w, h);
        depth = new Float32Array(w*h);
      }
      const packed = new Uint32Array(pixels.data.buffer);
      packed.fill(0xff242118);
      depth.fill(-Infinity);
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      const scale = h * .4 * zoom, pos = cloud.pos, colors = cloud.colors;
      const start = level*cloud.n*3, displayScale = h/650*Math.sqrt(zoom);
      for (let i = 0; i < pos.length; i+=3) {
        const radius = Math.max(.6, (cloud.sizes ? cloud.sizes[i/3]/32 : descriptions[key].radius) * displayScale);
        const cutoff = (radius + .28)**2;
        const x = pos[i]*cy+pos[i+2]*sy, z = -pos[i]*sy+pos[i+2]*cy;
        const px = w*.5+x*scale, py = h*.5-(pos[i+1]*cp-z*sp)*scale;
        const pz = pos[i+1]*sp+z*cp;
        const tint = .84+.16*Math.max(0,Math.min(1,(pz+1)/2));
        const c = start+i;
        const color = 0xff000000 | ((colors[c+2]*tint)<<16) | ((colors[c+1]*tint)<<8) | ((colors[c]*tint)|0);
        for (let v=Math.max(0,Math.ceil(py-radius));v<=Math.min(h-1,Math.floor(py+radius));v++) {
          for (let u=Math.max(0,Math.ceil(px-radius));u<=Math.min(w-1,Math.floor(px+radius));u++) {
            const at=v*w+u;
            if (pz>depth[at] && (u-px)**2+(v-py)**2<=cutoff) { depth[at]=pz; packed[at]=color; }
          }
        }
      }
      ctx.putImageData(pixels,0,0);
    };
  }
  let renderer = null;
  function draw() {
    scheduled = false;
    if (!cloud || !renderer) return;
    const dpr = Math.min(devicePixelRatio || 1, 1.5);
    const w = Math.max(1, Math.round(stage.clientWidth*dpr)), h = Math.max(1, Math.round(stage.clientHeight*dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width=w; canvas.height=h; }
    renderer();
    canvas.hidden = false;
    poster.hidden = true;
  }
  function repaint() {
    if (!scheduled) { scheduled=true; requestAnimationFrame(draw); }
  }
  function reset() { yaw=0; pitch=descriptions[key].pitch || 0; zoom=1; repaint(); }
  function scale(by) { zoom=Math.min(3.8,Math.max(.55,zoom*by)); repaint(); }
  function orbit(dx,dy) { yaw+=dx; pitch=Math.max(-1.5,Math.min(1.5,pitch+dy)); repaint(); }

  async function loadCloud() {
    if (!started) return;
    const token = ++loadId, requested = key;
    cloud=null; canvas.hidden=true; poster.hidden=false;
    try {
      if (!renderer) renderer = webglRenderer() || softwareRenderer();
      if (!renderer) throw new Error('3D display unavailable');
      if (!cache.has(key)) {
        cache.set(key, fetch('assets/point-clouds/'+key+'.bin').then(async response => {
          if (!response.ok) throw new Error('Point data unavailable');
          const raw=await response.arrayBuffer(), n=descriptions[requested].count;
          const hasSizes = Boolean(descriptions[requested].pointSizes);
          if (raw.byteLength !== n*(hasSizes ? 25 : 24)) throw new Error('Incomplete point data');
          return {raw,n,pos:new Float32Array(raw,0,n*3),colors:new Uint8Array(raw,n*12,n*12),sizes:hasSizes ? new Uint8Array(raw,n*24,n) : null};
        }).catch(err => { cache.delete(requested); throw err; }));
      }
      const data=await cache.get(key);
      if(token!==loadId)return;
      cloud=data;
      get('cloud-tools-wrap').hidden=false;
      help.textContent=defaultHelp;
      repaint();
    } catch {
      if(token!==loadId)return;
      get('cloud-tools-wrap').hidden=true;
      help.textContent='Showing the saved point-cloud view. Choose a color level to inspect the same points.';
    }
  }
  function updateLevel() {
    const info=descriptions[key];
    const name=level ? ('Level '+(level-1)+' · '+['Coarse','Middle','Fine'][level-1]) : 'Appearance';
    if (key === 'living-room') {
      const inside = get('inside-cloud-image');
      inside.src = 'assets/point-clouds/living-room-inside-'+level+'.webp';
      inside.alt = 'Living room point cloud from inside the room, '+name.toLowerCase();
    }
    get('cloud-readout').textContent=name;
    get('cloud-caption').textContent=info.notes[level];
    poster.src='assets/point-clouds/'+key+'-'+level+'.webp';
    poster.alt=info.name+' point cloud in '+name.toLowerCase()+' colors';
    canvas.setAttribute('aria-label', 'Rotatable '+info.name+' Gaussian point cloud, '+name);
    [...controls.children].forEach((button,i) => button.setAttribute('aria-pressed',String(i===level)));
    repaint();
  }
  function updateObject() {
    const info=descriptions[key];
    document.querySelectorAll('[data-cloud]').forEach(b => b.setAttribute('aria-pressed',String(b.dataset.cloud===key)));
    const isRoom = key === 'living-room';
    get('inside-cloud').hidden = !isRoom;
    get('cloud-credit').hidden = !isRoom;
    get('cloud-title').textContent = info.name+' point cloud';
    get('cloud-source').textContent = info.source || 'Studio capture';
    get('point-count').textContent=info.count.toLocaleString('en-US')+' points';
    controls.replaceChildren(...labels.map((label,i) => {
      const b=document.createElement('button'); b.type='button';
      const image=document.createElement('img'); image.alt=''; image.src='assets/point-clouds/'+key+'-'+i+'.webp';
      const text=document.createElement('span'); text.textContent=label;
      b.append(image,text); b.addEventListener('click',()=>{level=i;updateLevel();});
      return b;
    }));
    reset(); updateLevel(); loadCloud();
  }
  document.querySelectorAll('[data-cloud]').forEach(b=>b.addEventListener('click',()=>{
    if(key!==b.dataset.cloud || !cloud){key=b.dataset.cloud;updateObject();}
  }));
  get('zoom-in').addEventListener('click',()=>scale(1.25));
  get('zoom-out').addEventListener('click',()=>scale(1/1.25));
  get('cloud-reset').addEventListener('click',reset);
  canvas.addEventListener('pointerdown',e=>{
    if(drag || e.button!==0)return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove',e=>{
    if(!drag || e.pointerId!==drag.id)return;
    orbit((e.clientX-drag.x)*.009,(e.clientY-drag.y)*.009);
    drag.x=e.clientX;drag.y=e.clientY;
  });
  canvas.addEventListener('lostpointercapture',()=>{drag=null;});
  canvas.addEventListener('keydown',e=>{
    const handlers={ArrowLeft:()=>orbit(-.12,0),ArrowRight:()=>orbit(.12,0),ArrowUp:()=>orbit(0,-.12),ArrowDown:()=>orbit(0,.12),'+':()=>scale(1.15),'=':()=>scale(1.15),'-':()=>scale(1/1.15),Home:reset};
    if(handlers[e.key]){e.preventDefault();handlers[e.key]();}
  });
  new ResizeObserver(repaint).observe(stage);
  updateObject();
  const observer=new IntersectionObserver(entries=>{
    if(entries.some(e=>e.isIntersecting)){started=true;observer.disconnect();loadCloud();}
  },{rootMargin:'400px'});
  observer.observe(stage);
})();
