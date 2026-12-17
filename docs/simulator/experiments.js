import {thumbnail} from './viewport.js';

const $ = id => document.getElementById(id);
const byName = new Intl.Collator('en', {numeric:true});

async function get(url) {
  const response = await fetch(url, {cache:'no-store'});
  if (!response.ok) throw Error('Run unavailable. Refresh to see current runs.');
  return response.json();
}

// A published file is a champion. A server run is a folder containing the
// champion and, when available, its generation history.
async function catalog(native) {
  if (!native) {
    const groups = await get('published-runs/index.json');
    return groups.flatMap(({id, mode, task, champions}) => champions.map(entry => ({
      ...entry, id:entry.file, folder:id, name:entry.file.split('/').pop().replace(/\.json$/i,''), mode, task
    })));
  }
  const runs = await get('api/runs');
  return runs.map(run => {
    const parts = run.id.split('/');
    const name = parts.pop();
    return {...run, folder:parts.join('/') || '.', name:name === '.' ? 'Champion' : name};
  });
}

export function experiments(native, select, report, previewFrame) {
  const picker = $('collection'), list = $('champions');
  const tasks = new Map(Array.from($('task').options, option => [option.value, option.text]));
  let runs = [], history, active, selected, pinned, request = 0;
  const key = () => ['best','latest'].includes($('checkpoint').value)
    ? $('checkpoint').value : Number($('checkpoint').value);

  const previews = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting) continue;
      previews.unobserve(target);
      target.drawPreview();
    }
  }, {root:list, rootMargin:'80px'});

  function row(run) {
    if (run.button) return run.button;
    const button = $('creature').content.firstElementChild.cloneNode(true);
    const score = Number.isFinite(run.fitness) ? run.fitness.toFixed(4) : '—';
    const task = tasks.get(run.task) || run.task;
    button.querySelector('b').textContent = run.name;
    button.querySelector('.score').textContent = score;
    button.title = run.name
      + (run.reached == null ? '' : ' · Targets reached '+(100*run.reached).toFixed(1)+'%');
    function describe() {
      const mode = run.mode ? ' · '+run.mode[0].toUpperCase()+run.mode.slice(1) : '';
      button.querySelector('small').textContent = task+mode;
      button.setAttribute('aria-label', run.name+', '+task+mode+', fitness '+score);
    }
    describe();
    button.onclick = () => open(run);
    const canvas = button.querySelector('canvas');
    canvas.drawPreview = async () => {
      try {
        // Older servers omit mode and have no preview route. The simulator
        // can still supply a first frame for the browser to render.
        let frame = run.preview;
        if (native && 'mode' in run) {
          frame = await get('api/preview?run='+encodeURIComponent(run.id)).catch(() => null);
        }
        if (!frame) frame = await previewFrame(run);
        if (!run.mode && frame.mode) {
          run.mode = frame.mode;
          describe();
        }
        thumbnail(canvas, frame);
      } catch (error) {
        console.warn('Could not render thumbnail for', run.name, error);
        canvas.title = 'Preview unavailable';
        canvas.classList.add('unavailable');
      }
    };
    previews.observe(canvas);
    run.button = button;
    return button;
  }

  function highlight() {
    for (const button of list.children) button.setAttribute('aria-pressed', button === active?.button);
  }

  // Search across folders, retaining the current folder when it still matches.
  function filter(folder) {
    const query = $('search').value.trim().toLowerCase();
    const matches = runs.filter(run =>
      [run.folder, run.name, run.mode, run.task, tasks.get(run.task)]
        .join(' ').toLowerCase().includes(query));
    const folders = [...new Set(matches.map(run => run.folder))].sort(byName.compare);
    picker.replaceChildren(...folders.map(id => new Option(id === '.' ? 'Runs root' : id, id)));
    picker.disabled = !folders.length;
    if (folders.includes(folder)) picker.value = folder;
    const visible = matches.filter(run => run.folder === picker.value);
    visible.sort((a,b) => byName.compare(a.name, b.name));
    list.replaceChildren(...visible.map(row));
    list.scrollTop = 0;
    highlight();
    $('count').textContent = visible.length;
    $('catalogStatus').hidden = !!visible.length;
    $('catalogStatus').textContent = runs.length ? 'No matching creatures. Try a different search.'
      : 'No runs found. Upload a genotype to begin.';
    return visible;
  }
  function plot() {
    const canvas = $('plot'), ctx = canvas.getContext('2d');
    const {rows,task} = history;
    const {width:w,height:h} = canvas;
    ctx.clearRect(0,0,w,h);
    const chase = task === 'walking_predator_prey';
    const contest = chase || task === 'walking_cube';
    $('note').textContent = chase ? 'Predator fitness against that generation’s prey.' : contest ? 'Scores depend on each generation’s opponents.' : '';
    const chosen = key();
    const best = chosen === 'best' && !contest;
    selected = best ? rows.reduce((a,b) => !a || b[1]>a[1] ? b : a, null)
      : chosen === 'latest' || chosen === 'best' ? rows.at(-1) : rows.find(r => r[0] === chosen);
    $('pin').disabled = !selected && !pinned;
    $('comparison').textContent = '';
    if (pinned) {
      const difference = selected && task === pinned.task && !contest
        ? ' · Change '+(selected[1]-pinned.score).toFixed(3) : '';
      $('comparison').textContent = pinned.run+' · Gen '+pinned.generation+
        ' · Best '+pinned.score.toFixed(3)+difference;
    }
    $('gen').textContent = selected ? 'Gen '+selected[0] : '';
    for (const [id,i] of [['best',1],['mean',2]]) $(id).textContent = selected?.[i]?.toFixed(3) ?? '—';
    if (!rows.length) return;
    const mean = $('showMean').checked;
    let min = Infinity, max = -Infinity;
    for (const [,a,b] of rows) {
      min = Math.min(min,a,mean ? b ?? a : a);
      max = Math.max(max,a,mean ? b ?? a : a);
    }
    const x = g => 6+(w-12)*g/(rows.at(-1)[0]||1);
    for (const [index,color] of [[2,'#b19afa'],[1,'#72e7ca']]) {
      if (index === 2 && !mean) continue;
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (const row of rows) {
        if (row[index] != null) ctx.lineTo(x(row[0]),10+(h-20)*(max-row[index])/(max-min||1));
      }
      ctx.stroke();
    }
    if (selected) {
      ctx.fillStyle = '#ffffff88';
      ctx.fillRect(x(selected[0])-1,0,2,h);
    }
  }
  function choose() {
    if (!history) return;
    plot();
    const chosen = key(), i = history.checkpoints.indexOf(selected?.[0] ?? chosen);
    $('generation').value = i < 0 ? $('generation').max : i;
    const name = active.name + (selected ? ' · Gen '+selected[0] : '');
    select({run:active.id,key:chosen},history.task,name);
  }

  function clear(next = null) {
    ++request;
    active = next;
    history = null;
    $('watch').checked = false;
    $('history').hidden = true;
    highlight();
  }

  async function open(run, polling=false) {
    if (!polling) clear(run);
    if (!native) {
      select({published:run.file}, run.task, run.name);
      return;
    }
    const version = ++request;
    try {
      const data = await get('api/history?run='+encodeURIComponent(run.id));
      if (version !== request || (polling && !$('watch').checked)) return;
      if (polling && history?.updated === data.updated) return;
      history = data;
      $('history').hidden = !data.rows.length && !data.checkpoints.length;
      $('chart').hidden = !data.rows.length;
      $('checkpoint').replaceChildren(new Option('Champion','best'),new Option('Latest generation','latest'),
        ...data.checkpoints.map(g => new Option('Generation '+g,g)));
      $('generation').max = Math.max(0,data.checkpoints.length-1);
      $('generation').disabled = !data.checkpoints.length;
      if ($('watch').checked) $('checkpoint').value = 'latest';
      choose();
    } catch (e) { if (version === request) report(e.message); }
  }

  async function refresh() {
    const version = request;
    $('refresh').disabled = true;
    try {
      runs = await catalog(native);
      previews.disconnect();
      const visible = filter(picker.value || runs[0]?.folder);
      if (version !== request) return;
      const next = visible.find(run => run.id === active?.id) || visible[0];
      if (next) open(next);
      else if (!runs.length && !active) report('No runs found. Upload a genotype to begin.');
    } catch {
      $('catalogStatus').hidden = false;
      $('catalogStatus').textContent = 'Unable to load runs. Use Refresh to retry.';
      if (!active && version === request) report('Unable to load runs. Refresh or upload a genotype.');
    } finally {
      $('refresh').disabled = false;
    }
  }
  $('search').oninput = () => filter(picker.value || active?.folder || runs[0]?.folder);
  picker.onchange = () => {
    const [first] = filter(picker.value);
    if (first) open(first);
  };
  $('showMean').onchange = () => { if (history) plot(); };
  $('pin').onclick = () => {
    if (!history) return;
    if (pinned) pinned = null;
    else if (selected) pinned = {run:active.id, task:history.task, generation:selected[0], score:selected[1]};
    $('pin').textContent = pinned ? 'Clear comparison' : 'Pin generation to compare';
    plot();
  };
  $('refresh').onclick = refresh;
  $('checkpoint').onchange = () => {
    $('watch').checked = false;
    choose();
  };
  $('generation').oninput = () => {
    if (!history?.checkpoints.length) return;
    $('watch').checked = false;
    $('checkpoint').value = history.checkpoints[$('generation').value];
    plot();
  };
  $('generation').onchange = $('checkpoint').onchange;
  $('plot').onclick = event => {
    if (!history?.checkpoints.length || !history.rows.length) return;
    const gen = event.offsetX / $('plot').clientWidth * history.rows.at(-1)[0];
    $('checkpoint').value = history.checkpoints.reduce((a,b) => Math.abs(a-gen)<Math.abs(b-gen)?a:b);
    $('checkpoint').onchange();
  };
  $('watch').onchange = () => {
    if ($('watch').checked && history) {
      $('checkpoint').value = 'latest';
      choose();
    }
  };
  if (native) setInterval(() => {
    if (!document.hidden && $('watch').checked && active) open(active,true);
  },5000);
  refresh();
  return clear;
}
