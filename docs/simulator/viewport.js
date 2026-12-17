import * as T from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';

// MuJoCo uses half sizes and aligns cylinders and capsules with their local Z.
function shape([type, [x, y, z], , vertices, faces]) {
  switch (type) {
    case 7: {  // mesh body part: flat-shaded triangles in the geom frame
      const geometry = new T.BufferGeometry();
      geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
      geometry.setIndex(faces);
      const flat = geometry.toNonIndexed();
      geometry.dispose();
      flat.computeVertexNormals();
      return flat;
    }
    case 2: return new T.SphereGeometry(x, 24, 16);
    case 3: return new T.CapsuleGeometry(x, 2*y, 12, 32).rotateX(Math.PI/2);
    case 4: return new T.SphereGeometry(1, 40, 24).scale(x, y, z);
    case 5: return new T.CylinderGeometry(x, x, 2*y, 40).rotateX(Math.PI/2);
    case 6: return new T.BoxGeometry(2*x, 2*y, 2*z);
    default: throw Error('Unsupported shape ' + type);
  }
}

function bodyMesh(spec) {
  const [type,,role] = spec;
  const color = role === 'wall' ? 0xa5d8ec : type === 2 ? 0x1f2938 : role === 'cube' ? 0xff465d :
    role === 'b' ? 0x4ea6fc : 0xf58039;
  const mesh = new T.Mesh(shape(spec), new T.MeshStandardMaterial({color, roughness:.4, metalness:.13}));
  mesh.userData.role = role;
  mesh.receiveShadow = mesh.castShadow = true;
  return mesh;
}

const rotation = new T.Matrix4();
function setPose(mesh, p) {
  mesh.position.fromArray(p);
  rotation.set(p[3],p[4],p[5],0, p[6],p[7],p[8],0, p[9],p[10],p[11],0, 0,0,0,1);
  mesh.quaternion.setFromRotationMatrix(rotation);
}

function clearMeshes(group) {
  for (const mesh of group.children) {
    mesh.geometry.dispose();
    mesh.material.dispose();
  }
  group.clear();
}

// Share one small WebGL context across the list. Fit each rotated silhouette
// independently so even long, thin swimmers fill the thumbnail.
let previewRenderer;
export function thumbnail(canvas, frame) {
  if (!previewRenderer) {
    previewRenderer = new T.WebGLRenderer({antialias:true, alpha:true});
    previewRenderer.setSize(canvas.width, canvas.height, false);
  }
  const scene = new T.Scene(), models = new T.Group();
  const sun = new T.DirectionalLight(0xfff0d9, 3.2);
  sun.position.set(-2,4,3);
  scene.add(models, sun, new T.HemisphereLight(0xfffaff, 0x899ac2, 2));
  const view = new T.Matrix4().lookAt(new T.Vector3(.48,-1,.72), new T.Vector3(), new T.Vector3(0,0,1));
  models.quaternion.setFromRotationMatrix(view).invert();
  try {
    frame.geometry.forEach((spec,i) => {
      const mesh = bodyMesh(spec);
      setPose(mesh, frame.poses[i]);
      models.add(mesh);
    });
    const bounds = new T.Box3().setFromObject(models, true);
    const size = bounds.getSize(new T.Vector3());
    const aspect = canvas.width / canvas.height;
    const h = .56 * Math.max(size.y, size.x / aspect);
    // Give long, hair-thin limbs a visible stroke at list scale. This only
    // changes the thumbnail meshes, never the simulation or its viewport.
    const stroke = 5*h / canvas.height;
    for (const mesh of models.children) {
      mesh.geometry.computeBoundingBox();
      const part = mesh.geometry.boundingBox.getSize(new T.Vector3());
      if (Math.max(part.x,part.y,part.z) < stroke) continue;
      for (const axis of ['x','y','z']) {
        if (part[axis] > 0 && part[axis] < stroke) mesh.scale[axis] = stroke / part[axis];
      }
    }
    const camera = new T.OrthographicCamera(-h*aspect, h*aspect, h, -h, .01, size.z+2);
    bounds.getCenter(camera.position);
    camera.position.z = bounds.max.z+1;
    previewRenderer.render(scene, camera);
    canvas.getContext('2d').drawImage(previewRenderer.domElement, 0, 0);
  } finally {
    clearMeshes(models);
  }
}

export function viewport(canvas) {
  const renderer = new T.WebGLRenderer({canvas, antialias:true, alpha:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(42, 1, .005, 1000);
  camera.up.set(0,0,1);
  const orbit = new OrbitControls(camera, canvas);
  orbit.enableDamping = true;
  orbit.minDistance = .075;
  orbit.maxDistance = 150;
  const models = new T.Group();
  const fill = new T.HemisphereLight(0xfffaff, 0x899ac2, 1.65);
  fill.position.set(0,0,1);
  const sun = new T.DirectionalLight(0xfff0d9, 2.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024,1024);
  sun.shadow.bias = -.0004;
  const rim = new T.DirectionalLight(0xaadfff, 2.3);
  rim.position.set(-2,4,1);
  const floor = new T.Mesh(new T.PlaneGeometry(500,500), new T.ShadowMaterial({opacity:.44,depthWrite:false}));
  floor.receiveShadow = true;
  // Sample in world coordinates so the grid stays fixed while following a body.
  const grid = new T.Mesh(new T.PlaneGeometry(500,500), new T.ShaderMaterial({
    transparent:true, depthWrite:false, side:T.DoubleSide,
    uniforms:{distanceScale:{value:1}},
    vertexShader:`
      varying vec3 world;
      void main() {
        world = (modelMatrix * vec4(position,1.)).xyz;
        gl_Position = projectionMatrix * viewMatrix * vec4(world,1.);
      }`,
    fragmentShader:`
      varying vec3 world;
      uniform float distanceScale;
      float lines(vec2 p) {
        vec2 width = max(fwidth(p), vec2(0.00001));
        vec2 line = abs(fract(p-0.5)-0.5) / width;
        return (1.0 - smoothstep(0.0, 1.1, min(line.x,line.y))) *
          (1.0 - smoothstep(.15, .5, max(width.x,width.y)));
      }
      void main() {
        float depth = length(world-cameraPosition)/distanceScale;
        float alpha = (0.14 * lines(world.xy*4.) + 0.16 * lines(world.xy)) *
          (1.0 - smoothstep(.7, 2.3, depth));
        gl_FragColor = vec4(.51,.69,.83,alpha);
      }`
  }));
  scene.fog = new T.FogExp2(0x17212d, .085);
  const target = new T.Mesh(new T.SphereGeometry(.08, 32, 20), new T.MeshBasicMaterial({color:0xfff4af}));
  const halo = document.createElement('canvas');
  halo.width = halo.height = 128;
  const ctx = halo.getContext('2d');
  const gradient = ctx.createRadialGradient(64,64,0,64,64,64);
  gradient.addColorStop(0, '#fff7be');
  gradient.addColorStop(.28, '#ffbb4299');
  gradient.addColorStop(1, '#ffaf1c00');
  ctx.fillStyle = gradient;
  ctx.fillRect(0,0,128,128);
  const glow = new T.Sprite(new T.SpriteMaterial({map:new T.CanvasTexture(halo), blending:T.AdditiveBlending,depthWrite:false}));
  glow.scale.setScalar(.66);
  target.add(glow, new T.PointLight(0xffc956, .17, 1));
  target.visible = false;
  scene.add(models, fill, sun, sun.target, rim, floor, grid, target);

  const center = new T.Vector3(), followAnchor = new T.Vector3();
  let follow = true, walking = false, radius = 1;
  let roots, drag, pending;

  function home() {
    followAnchor.copy(center);
    const bounds = new T.Box3().setFromObject(models, true);
    if (target.visible) bounds.expandByPoint(target.position);
    const size = bounds.getSize(new T.Vector3());
    radius = Math.max(.12, Math.max(size.x, size.y, size.z) * .5);
    const wide = size.x > 2*size.z && size.x > 2*size.y;
    const distance = radius * (wide ? Math.max(2.4, 4/camera.aspect) : 4.2/Math.min(1,camera.aspect));
    bounds.getCenter(orbit.target);
    camera.position.set(wide ? .22 : .68,-1,.61).normalize().multiplyScalar(distance).add(orbit.target);
    Object.assign(sun.shadow.camera, {left:-radius*3,right:radius*3,top:radius*3,
      bottom:-radius*3,near:.01,far:radius*14});
    sun.shadow.camera.updateProjectionMatrix();
    orbit.update();
  }

  function update(frame, moved = false) {
    roots = frame.roots;
    center.fromArray(frame.center);
    if (follow && !frame.geometry && !drag && !moved) {
      const delta = center.clone().sub(followAnchor);
      // Let the creature bob within the frame without bouncing the camera.
      // Follow only the excess height on sustained climbs and falls.
      const margin = orbit.getDistance() * .1;
      delta.z -= T.MathUtils.clamp(delta.z, -margin, margin);
      followAnchor.add(delta);
      orbit.target.add(delta);
      camera.position.add(delta);
    } else {
      followAnchor.copy(center);
    }
    target.visible = !!frame.light;
    if (frame.light) target.position.fromArray(frame.light);
    frame.poses.forEach((p,i) => setPose(models.children[i], p));
    if (frame.geometry) home();
    sun.target.position.copy(center);
    sun.position.set(2,-3,5).multiplyScalar(radius).add(center);
    grid.position.x = Math.round(center.x);
    grid.position.y = Math.round(center.y);
    floor.position.x = center.x;
    floor.position.y = center.y;
  }

  function build(frame, task) {
    cancelDrag();
    clearMeshes(models);
    walking = task.startsWith('walking');
    floor.visible = !task.startsWith('swimming');
    // Swimming also has a fixed reference plane, even without floor contacts.
    grid.position.z = floor.position.z = frame.floor;
    for (const spec of frame.geometry) models.add(bodyMesh(spec));
    update(frame);
  }

  const ray = new T.Raycaster();
  function pointerRay(event) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera({x:(event.clientX-rect.left)/rect.width*2-1,
      y:1-(event.clientY-rect.top)/rect.height*2}, camera);
    return ray;
  }
  function dragPlane(point, level) {
    const normal = level ? new T.Vector3(0,0,1) : camera.getWorldDirection(new T.Vector3());
    return new T.Plane().setFromNormalAndCoplanarPoint(normal, point);
  }
  function project(event, plane) {
    const point = pointerRay(event).ray.intersectPlane(plane, new T.Vector3());
    return point && point.distanceTo(camera.position) < camera.far ? point : null;
  }
  function endDrag(event) {
    if (!drag || (event && event.pointerId !== drag.id)) return;
    if (canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
    drag = null;
    orbit.enabled = true;
  }
  function cancelDrag() {
    endDrag();
    pending = null;
  }
  // Pick before OrbitControls handles the press. Leave empty space and
  // secondary buttons to the normal camera gestures.
  canvas.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || drag || !roots) return;
    const pointer = pointerRay(event);
    // The light often overlaps a moving limb. Prefer its solid core, not the halo.
    const lightHit = target.visible && pointer.intersectObject(target, false)[0];
    const hit = lightHit || pointer.intersectObjects(models.children, false)[0];
    if (!hit) return;
    const role = hit.object.userData.role;
    if (role && !roots[role]) return;
    const origin = role ? new T.Vector3().fromArray(roots[role]) : target.position.clone();
    const plane = dragPlane(lightHit ? origin : hit.point, walking && !(role && event.shiftKey));
    const anchor = project(event, plane);
    if (!anchor) return;
    drag = {id:event.pointerId, role, plane, offset:origin.sub(anchor)};
    orbit.enabled = false;
    canvas.setPointerCapture(event.pointerId);
  }, true);
  canvas.addEventListener('pointermove', event => {
    if (!drag || event.pointerId !== drag.id) return;
    const point = project(event, drag.plane);
    if (!point) return;
    const position = point.add(drag.offset).toArray();
    pending = drag.role ? {move:{role:drag.role, position}} : {light:position};
    drag.held = pending.move;
  });
  for (const type of ['pointerup','pointercancel','lostpointercapture']) {
    canvas.addEventListener(type, endDrag);
  }
  canvas.ondblclick = event => {
    if (!target.visible) return;
    const point = project(event, dragPlane(target.position, walking));
    if (point) pending = {light:point.toArray()};
  };
  function resize() {
    const {clientWidth:w, clientHeight:h} = canvas;
    if (!w || !h) return;
    camera.aspect = w/h;
    camera.updateProjectionMatrix();
    renderer.setSize(w,h,false);
  }
  new ResizeObserver(resize).observe(canvas);
  resize();
  return {
    build, update, home, cancelDrag,
    interaction(steps) {
      // Keep the latest pointer sample while a frame is in flight, including
      // the final position after release. A paused scene needs just one update.
      const change = pending || (steps && drag?.held ? {move:drag.held} : null);
      pending = null;
      return change;
    },
    follow: value => follow = value,
    grid: value => grid.visible = value,
    draw() {
      if (!drag) orbit.update();
      grid.material.uniforms.distanceScale.value = orbit.getDistance();
      scene.fog.density = .24 / orbit.getDistance();
      renderer.render(scene, camera);
    }
  };
}
