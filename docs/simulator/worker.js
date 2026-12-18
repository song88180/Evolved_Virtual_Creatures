// Run both WASM engines off the UI thread. Only JSON crosses the worker boundary.
async function initialize() {
  const pyBase = 'https://cdn.jsdelivr.net/pyodide/v0.29.3/full/';
  const mjBase = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.10.0/';
  const [{loadPyodide}, {default: loadPhysics}] = await Promise.all([
    import(pyBase + 'pyodide.mjs'), import(mjBase + 'mujoco.js')
  ]);
  const [py, physics, bundle, adapter] = await Promise.all([
    loadPyodide({indexURL: pyBase, packages: ['numpy']}),
    loadPhysics({locateFile: file => mjBase + file}),
    fetch('runtime.zip').then(r => r.arrayBuffer()),
    fetch('bridge.py').then(r => r.text())
  ]);
  self.physics = physics;
  py.unpackArchive(bundle, 'zip');
  py.FS.writeFile('bridge.py', adapter);
  return py.runPython('from bridge import dispatch\ndispatch');
}

const ready = initialize();
self.onmessage = async ({data, ports}) => {
  const reply = ports[0] || self;
  try {
    const dispatch = await ready;
    reply.postMessage(JSON.parse(dispatch(JSON.stringify(data))));
  } catch (error) {
    console.error(error);
    reply.postMessage({error: error.message.trim().split('\n').pop()});
  } finally {
    ports[0]?.close();
  }
};
