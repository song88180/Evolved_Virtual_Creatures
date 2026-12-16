import {viewport} from './viewport.js';
import {experiments, publishedRuns} from './experiments.js';

const $ = id => document.getElementById(id);
const native = document.documentElement.dataset.engine === 'native';
const gallery = [
  ['ray', 'Ribbon', 'swimming_target', 'Graph'],
  ['walker', 'Skipper', 'walking_target', 'Graph'],
  ['star', 'Manta', 'swimming_target', 'Graph'],
  ['racer', 'Sprinter', 'walking_x', 'Neural'],
  ['cube', 'Grappler', 'walking_cube', 'Neural']
];
const error = text => {
  $('message').textContent = text;
  $('message').hidden = false;
};
let source, title, playing = false, speed = 1, stepOnce = false;
let busy = false, dt = 0, elapsed = 0, revision = 0, pendingLoad;
const viewport3d = (() => {
  try { return viewport($('view')); }
  catch (e) { error('Unable to start 3D rendering. Check WebGL 2 support.'); throw e; }
})();

function play(value) {
  playing = value;
  const status = !dt ? 'Loading' : playing ? 'Live' : 'Paused';
  $('status').textContent = $('status').dataset.state = status;
  $('playIcon').setAttribute('d',playing ? 'M5 4h5v16H5zM14 4h5v16h-5z' : 'M6 4v16l14-8z');
  $('play').disabled = $('step').disabled = !dt;
}
function fail(text) {
  dt = 0;
  play(false);
  $('status').textContent = 'Stopped';
  error(text);
}

let socket, worker;
function transport() {
  if (!native) {
    if (!worker) worker = new Worker('worker.js',{type:'module'});
    return worker;
  }
  if (!socket || socket.readyState >= WebSocket.CLOSING) {
    socket = new WebSocket('ws://'+location.host+'/ws');
  }
  return socket;
}

// At most one request is in flight. Accumulate simulation time instead of
// queuing hundreds of frames on a slow connection. Discard superseded loads.
function send(message) {
  const version = revision;
  const channel = transport();
  busy = true;
  channel.onmessage = event => {
    busy = false;
    if (version !== revision) return;
    const frame = native ? JSON.parse(event.data) : event.data;
    if (frame.error) return fail(frame.error);
    if (frame.geometry) {
      viewport3d.build(frame,$('task').value);
      dt = frame.dt;
      $('mode').textContent = frame.mode;
      $('parts').textContent = frame.geometry.filter(g => g[2] !== 'cube').length;
      $('motors').textContent = frame.motors;
      $('targetHint').hidden = !frame.light;
      $('message').hidden = true;
      play(true);
    } else viewport3d.update(frame, !!message.move);
    $('time').textContent = frame.time.toFixed(2)+' s';
    signals(frame.signals);
  };
  channel.onerror = () => {
    busy = false;
    if (!native) { worker.terminate(); worker = null; }
    fail('Engine unavailable. Check your connection and restart the simulation.');
  };
  if (native) {
    channel.onclose = () => {
      if (channel !== socket) return;
      busy = false;
      fail('Disconnected. Restart the simulation to reconnect.');
    };
    const write = () => channel.send(JSON.stringify(message));
    if (channel.readyState === WebSocket.OPEN) write();
    else channel.onopen = write;
  } else channel.postMessage(message);
}

function signals(values) {
  const ctx = $('signals').getContext('2d');
  ctx.clearRect(0,0,460,60);
  const width = Math.min(36,460/values.length);
  ctx.fillStyle = '#425367';
  ctx.fillRect(0,29,460,2);
  values.forEach((v,i) => {
    ctx.fillStyle = v<0?'#baa1ff':'#72e7ca';
    ctx.fillRect(i*width,30,width-3,-Math.max(-1,Math.min(1,v))*29);
  });
  $('signals').title = 'First '+values.length+' control values, clipped to ±1';
}
let last = performance.now();
function tick(now) {
  const delta = Math.min(.1,(now-last)/1000);
  last = now;
  if (playing) elapsed = Math.min(.25,elapsed+delta*speed);
  if (!busy && pendingLoad) {
    send(pendingLoad);
    pendingLoad = null;
  } else if (!busy && dt) {
    const steps = stepOnce ? 1 : playing ? Math.min(25,Math.floor(elapsed/dt)) : 0;
    const interaction = viewport3d.interaction(steps);
    if (steps || interaction) {
      if (playing) elapsed = Math.max(0,elapsed-steps*dt);
      send({action:'advance', steps, ...interaction});
      stepOnce = false;
    }
  }
  viewport3d.draw();
  requestAnimationFrame(tick);
}

async function specimen(source) {
  if (typeof source !== 'string' && !source.published) return source;
  const path = typeof source === 'string' ? 'gallery/'+source+'.json' : 'published-runs/'+source.published;
  const response = await fetch(path);
  if (!response.ok) throw Error('Unable to load specimen.');
  return {genotype:await response.json()};
}
let uploadedOpponent;
async function load() {
  const version = ++revision;
  const task = $('task').value;
  const contest = task === 'walking_cube';
  $('versus').hidden = !contest;
  dt = elapsed = 0;
  stepOnce = false;
  pendingLoad = null;
  viewport3d.cancelDrag();
  play(false);
  error(native ? 'Preparing simulation…' : 'Loading MuJoCo and Python in your browser…');
  try {
    const primary = await specimen(source);
    const other = $('opponent').value;
    const opponent = !contest || !other ? null : other === 'upload' ? uploadedOpponent : await specimen(other);
    if (version !== revision) return;
    $('name').textContent = title;
    $('taskName').textContent = $('task').selectedOptions[0].text;
    pendingLoad = {action:'load',task,source:primary,opponent};
  } catch(e) { if (version === revision) fail(e.message); }
}

function select(next,task,name) {
  title = name;
  source = next;
  $('task').value = task;
  for (const button of $('gallery').children) button.classList.toggle('active', button.dataset.id === next);
  load();
}
for (const [id,name,task,mode] of gallery) {
  const button = document.createElement('button');
  button.className = 'specimen';
  button.dataset.id = id;
  const description = task.split('_')[0].replace(/^./,s=>s.toUpperCase());
  button.innerHTML = '<img alt="" src="gallery/'+id+'.png"><span><b>'+name+'</b><small>'+description+' · '+mode+'</small></span>';
  button.onclick = () => select(id,task,name);
  $('gallery').append(button);
  $('opponent').append(new Option(name,id));
}

function tab(runs) {
  $('galleryTab').classList.toggle('active',!runs);
  $('runsTab').classList.toggle('active',runs);
  $('gallery').hidden = runs;
  $('runs').hidden = !runs || !native;
  $('published').hidden = !runs || native;
  if (!runs) $('watch').checked = false;
}
if (native) {
  $('engine').textContent = 'MuJoCo · Server';
  $('docs').hidden = true;
}
const openRuns = native ? experiments(select,error) : publishedRuns(select);
$('runsTab').onclick = () => { tab(true); openRuns(); };
$('galleryTab').onclick = () => tab(false);
$('task').onchange = $('opponent').onchange = $('reset').onclick = load;
$('play').onclick = () => play(!playing);
$('step').onclick = () => { play(false); stepOnce = true; };
$('home').onclick = viewport3d.home;
for (const id of ['follow','grid']) $(id).onclick = () => {
  const enabled = $(id).getAttribute('aria-pressed') !== 'true';
  $(id).setAttribute('aria-pressed',enabled);
  viewport3d[id](enabled);
};
$('full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.querySelector('article').requestFullscreen();
for (const b of document.querySelectorAll('[data-speed]')) b.onclick = () => {
  speed = Number(b.dataset.speed);
  for (const other of b.parentNode.children) other.classList.toggle('active',other===b);
};
document.addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target === document.body) {e.preventDefault(); $('play').click();}
});
for (const id of ['upload','other']) $(id).onclick = () => {
  $('file').value = '';
  $('file').onchange = async () => {
    const file = $('file').files[0];
    if (!file) return;
    try {
      if (file.size > 7*1024*1024) throw Error('Choose a genotype under 7 MiB.');
      const genotype = JSON.parse(await file.text());
      if (id === 'other') {
        uploadedOpponent = {genotype};
        $('opponent').querySelector('[value=upload]')?.remove();
        $('opponent').append(new Option(file.name,'upload',true,true));
        load();
      } else {
        tab(false);
        select({genotype},$('task').value,file.name);
      }
    } catch(e) {error(e.message);}
  };
  $('file').click();
};

if (!native && location.hash === '#runs') $('runsTab').click();
else $('gallery').firstChild.click();
requestAnimationFrame(tick);
