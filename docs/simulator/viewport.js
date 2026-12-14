import * as T from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';

// MuJoCo uses half sizes and aligns cylinders and capsules with their local Z.
function shape([type, [x, y, z]]) {
  switch (type) {
    case 2: return new T.SphereGeometry(x, 24, 16);
    case 3: return new T.CapsuleGeometry(x, 2*y, 12, 32).rotateX(Math.PI/2);
    case 4: return new T.SphereGeometry(1, 40, 24).scale(x, y, z);
    case 5: return new T.CylinderGeometry(x, x, 2*y, 40).rotateX(Math.PI/2);
    case 6: return new T.BoxGeometry(2*x, 2*y, 2*z);
    default: throw Error('Unsupported shape ' + type);
  }
}

export function viewport(canvas, moveLight) {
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

  const center = new T.Vector3(), previous = new T.Vector3();
  const rotation = new T.Matrix4();
  let follow = true, swim = false, radius = 1;

  function home() {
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

  function update(frame) {
    center.fromArray(frame.center);
    if (follow && !frame.geometry) {
      const delta = center.clone().sub(previous);
      orbit.target.add(delta);
      camera.position.add(delta);
    }
    previous.copy(center);
    target.visible = !!frame.light;
    if (frame.light) target.position.fromArray(frame.light);
    frame.poses.forEach((p,i) => {
      const obj = models.children[i];
      obj.position.fromArray(p);
      rotation.set(p[3],p[4],p[5],0, p[6],p[7],p[8],0, p[9],p[10],p[11],0, 0,0,0,1);
      obj.quaternion.setFromRotationMatrix(rotation);
    });
    if (frame.geometry) home();
    sun.target.position.copy(center);
    sun.position.set(2,-3,5).multiplyScalar(radius).add(center);
    // A swimming world has no solid floor. Keep the reference grid below it.
    grid.position.set(Math.round(center.x),Math.round(center.y),
      swim ? center.z-radius*1.4 : floor.position.z);
    floor.position.x = center.x;
    floor.position.y = center.y;
  }

  function build(frame, task) {
    for (const mesh of models.children) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    models.clear();
    swim = task.startsWith('swimming');
    floor.visible = !swim;
    floor.position.z = frame.floor;
    for (const spec of frame.geometry) {
      const [type,,role] = spec;
      const color = type === 2 ? 0x1f2938 : role === 'cube' ? 0xff465d :
        role === 'b' ? 0x4ea6fc : 0xf58039;
      const mesh = new T.Mesh(shape(spec), new T.MeshStandardMaterial({color, roughness:.4, metalness:.13}));
      mesh.receiveShadow = mesh.castShadow = true;
      models.add(mesh);
    }
    update(frame);
  }

  canvas.ondblclick = event => {
    if (!target.visible) return;
    const ray = new T.Raycaster();
    ray.setFromCamera({x:event.offsetX/canvas.clientWidth*2-1, y:1-event.offsetY/canvas.clientHeight*2}, camera);
    // Walkers aim on a level plane. Swimmers can aim above and below themselves.
    const normal = swim ? camera.getWorldDirection(new T.Vector3()) : new T.Vector3(0,0,1);
    const plane = new T.Plane().setFromNormalAndCoplanarPoint(normal, target.position);
    const point = ray.ray.intersectPlane(plane, new T.Vector3());
    if (point) moveLight(point.toArray());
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
    build, update, home,
    follow: value => follow = value,
    grid: value => grid.visible = value,
    draw() {
      orbit.update();
      grid.material.uniforms.distanceScale.value = orbit.getDistance();
      scene.fog.density = .24 / orbit.getDistance();
      renderer.render(scene, camera);
    }
  };
}
