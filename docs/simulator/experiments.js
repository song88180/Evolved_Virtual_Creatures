const $ = id => document.getElementById(id);

async function get(url) {
  const response = await fetch(url, {cache:'no-store'});
  if (!response.ok) throw Error('Run unavailable. Refresh to see current runs.');
  return response.json();
}

// The Pages catalog contains ranked champions, with no generation history.
export function publishedRuns(select) {
  let catalog, loading = false;
  const picker = $('collection');
  const list = $('champions');
  function render() {
    const {mode, task, champions} = catalog[picker.selectedIndex];
    const controller = mode[0].toUpperCase() + mode.slice(1);
    list.replaceChildren(...champions.map(({rank, seed, fitness, reached, file}) => {
      const button = document.createElement('button');
      button.className = 'ranking';
      const percent = Number((reached * 100).toFixed(1)) + '%';
      const score = fitness.toFixed(4);
      button.setAttribute('aria-label', 'Rank '+rank+', seed '+seed+', fitness '+score+', targets reached '+percent);
      for (const value of [rank, seed, score, percent]) {
        const cell = document.createElement('span');
        cell.textContent = value;
        button.append(cell);
      }
      button.onclick = () => {
        for (const row of list.children) row.setAttribute('aria-pressed', row === button);
        select({published:file}, task, controller+' #'+rank+' · Seed '+seed);
      };
      return button;
    }));
    list.firstChild.click();
  }
  picker.onchange = render;
  return async () => {
    if (loading) return;
    if (catalog) {
      list.querySelector('[aria-pressed=true]').click();
      return;
    }
    loading = true;
    $('catalogStatus').textContent = 'Loading runs…';
    try {
      const data = await get('published-runs/index.json');
      if ($('published').hidden) return;
      if (!data.length) throw Error('No published runs.');
      picker.replaceChildren(...data.map(c => new Option(c.id, c.id)));
      catalog = data;
      render();
      $('catalogStatus').hidden = true;
      $('rankings').hidden = false;
    } catch {
      catalog = null;
      $('catalogStatus').textContent = 'Unable to load published runs. Select Runs to retry.';
    } finally { loading = false; }
  };
}

export function experiments(select, report) {
  let catalog = [], history, selectedRun, selected, pinned, request = 0;
  const key = () => ['best','latest'].includes($('checkpoint').value)
    ? $('checkpoint').value : Number($('checkpoint').value);
  function showRows() {
    const filter = $('search').value.toLowerCase();
    const runs = catalog.filter(r => (r.task+' '+r.id).toLowerCase().includes(filter));
    $('run').replaceChildren(...runs.map(r => new Option(r.id,r.id)));
    if (runs.some(r => r.id === selectedRun)) $('run').value = selectedRun;
    else $('run').selectedIndex = -1;
    if (!runs.length) $('run').append(new Option('No matching runs',''));
  }
  function plot() {
    const canvas = $('plot'), ctx = canvas.getContext('2d');
    const {rows,task} = history;
    const {width:w,height:h} = canvas;
    ctx.clearRect(0,0,w,h);
    $('note').textContent = task === 'walking_cube' ? 'Scores depend on each generation’s opponents.' : '';
    const chosen = key();
    const best = chosen === 'best' && task !== 'walking_cube';
    selected = best ? rows.reduce((a,b) => !a || b[1]>a[1] ? b : a, null)
      : chosen === 'latest' || chosen === 'best' ? rows.at(-1) : rows.find(r => r[0] === chosen);
    $('pin').disabled = !selected && !pinned;
    $('comparison').textContent = '';
    if (pinned) {
      const difference = selected && task === pinned.task && task !== 'walking_cube'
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
    const name = selectedRun.split('/').pop() + ' · ' + ($('gen').textContent || chosen);
    select({run:selectedRun,key:chosen},history.task,name);
  }
  async function open(run, polling=false) {
    const version = ++request;
    try {
      const data = await get('api/history?run='+encodeURIComponent(run));
      if (version !== request || $('runs').hidden || (polling && !$('watch').checked)) return;
      if (polling && history?.updated === data.updated) return;
      history = data;
      selectedRun = run;
      $('checkpoint').replaceChildren(new Option('Champion','best'),new Option('Latest generation','latest'),
        ...data.checkpoints.map(g => new Option('Generation '+g,g)));
      $('generation').max = Math.max(0,data.checkpoints.length-1);
      $('generation').disabled = !data.checkpoints.length;
      if ($('watch').checked) $('checkpoint').value = 'latest';
      choose();
    } catch (e) { if (version === request) report(e.message); }
  }
  async function refresh() {
    try {
      catalog = await get('api/runs');
      showRows();
      if ($('runs').hidden) return;
      if (!$('run').length || !$('run').options[0].value) {
        report('No matching runs. Check the filter and --runs directory.');
        return;
      }
      if (!$('run').value) $('run').selectedIndex = 0;
      open($('run').value);
    } catch (e) { report(e.message); }
  }
  $('search').oninput = showRows;
  $('showMean').onchange = () => { if (history) plot(); };
  $('pin').onclick = () => {
    if (!history) return;
    if (pinned) pinned = null;
    else if (selected) pinned = {run:selectedRun, task:history.task, generation:selected[0], score:selected[1]};
    $('pin').textContent = pinned ? 'Clear comparison' : 'Pin generation to compare';
    plot();
  };
  $('refresh').onclick = refresh;
  $('run').onchange = () => {
    $('watch').checked = false;
    if ($('run').value) open($('run').value);
  };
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
  setInterval(() => {
    if (!document.hidden && !$('runs').hidden && $('watch').checked && selectedRun) open(selectedRun,true);
  },5000);
  return refresh;
}
