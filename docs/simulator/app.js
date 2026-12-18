import {viewport} from './viewport.js';
import {experiments, publishedRuns} from './experiments.js';

const $ = id => document.getElementById(id);
const native = document.documentElement.dataset.engine === 'native';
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
const serverSocket = () => new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://')+location.host+'/ws');
function transport() {
  if (!native) {
    if (!worker) worker = new Worker('worker.js',{type:'module'});
    return worker;
  }
  if (!socket || socket.readyState >= WebSocket.CLOSING) {
    socket = serverSocket();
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
      $('parts').textContent = frame.geometry.filter(g => g[2] === 'a' || g[2] === 'b').length;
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

// Ask for one neutral pose without replacing the creature being played.
// A native socket owns a simulation. The shared Pages worker replies to a
// private port so preview frames never reach the playback message handler.
async function previewFrame(run) {
  const source = native ? {run:run.id,key:'best'} : await specimen({published:run.file});
  const message = {action:native ? 'load' : 'preview', task:'swimming_x', source};
  const channel = native ? serverSocket() : new MessageChannel();
  const receiver = native ? channel : channel.port1;
  let timer;
  try {
    return await new Promise((resolve,reject) => {
      const failed = () => reject(Error('No preview frame received.'));
      timer = setTimeout(failed, 30000);
      receiver.onmessage = ({data}) => {
        const frame = native ? JSON.parse(data) : data;
        if (frame.error) reject(Error(frame.error));
        else resolve(frame);
      };
      if (native) {
        channel.onerror = channel.onclose = failed;
        channel.onopen = () => channel.send(JSON.stringify(message));
      } else {
        transport().postMessage(message, [channel.port2]);
      }
    });
  } finally {
    clearTimeout(timer);
    receiver.close();
  }
}

let uploadedOpponent;
async function load() {
  const version = ++revision;
  const task = $('task').value;
  const chase = task === 'walking_predator_prey';
  const contest = task === 'walking_cube' || chase;
  document.querySelector('label[for=opponent]').textContent = chase ? 'Prey (blue)' : 'Opponent';
  $('opponent').options[0].text = chase && source?.run ? 'Same generation' : 'Mirror match';
  $('versus').hidden = !contest;
  if (!source) return;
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
  load();
}
if (native) {
  $('engine').textContent = 'MuJoCo · Server';
  $('docs').hidden = true;
}
const clearRun = experiments(native,select,fail,previewFrame);
const panelToggle = $('panelToggle');
panelToggle.onclick = () => {
  const panel = $('sidebar');
  panel.inert = !panel.inert;
  panelToggle.setAttribute('aria-expanded', !panel.inert);
  panelToggle.title = panel.inert ? 'Show creatures and settings' : 'Hide creatures and settings';
  panelToggle.setAttribute('aria-label', panelToggle.title);
};
$('task').onchange = () => {
  $('watch').checked = false;
  load();
};
$('opponent').onchange = $('reset').onclick = load;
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
        clearRun();
        select({genotype},$('task').value,file.name);
      }
    } catch(e) {error(e.message);}
  };
  $('file').click();
};

requestAnimationFrame(tick);
