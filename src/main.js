// Neural Network Visualizer 3D. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { Network, DATASETS, makeData, rng } from './network.js';
const $ = (id) => document.getElementById(id),
  PINK = new THREE.Color('#d6336c'),
  TEAL = new THREE.Color('#0f857c'),
  PALE = new THREE.Color('#f7f4fb');
const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(),
  camera = new THREE.PerspectiveCamera(34, 1, 0.1, 200),
  controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight('#fff', '#b9a9d0', 2.6));
const sun = new THREE.DirectionalLight('#fff', 1.4);
sun.position.set(3, 9, 5);
scene.add(sun);
const N = 40,
  S = 4.4,
  H = 2.2,
  X = 5.4; // landscape resolution, width, height and x position
const land = new THREE.Mesh(
  new THREE.PlaneGeometry(S, S, N, N),
  new THREE.MeshStandardMaterial({ vertexColors: true, side: 2, roughness: 0.75 }),
);
land.geometry.rotateX(-Math.PI / 2);
land.geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array((N + 1) ** 2 * 3), 3));
land.position.set(X, -H / 2, 0);
scene.add(land);
const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.065, 12, 8), new THREE.MeshStandardMaterial(), 240);
scene.add(dots);
const netGroup = new THREE.Group();
scene.add(netGroup);
let net,
  data,
  unseen,
  playing = true,
  losses = [],
  nodes = [],
  edges,
  probe = 0,
  M = new THREE.Matrix4(),
  col = new THREE.Color();
function reset() {
  const r = rng((Math.random() * 1e9) | 0),
    n = +$('noise').value;
  data = makeData($('data').value, 240, n, r);
  unseen = makeData($('data').value, 400, n, r);
  net = new Network([2, ...Array(+$('layers').value).fill(+$('width').value), 1], $('act').value, r);
  losses = [];
  netGroup.traverse((o) => {
    o.geometry?.dispose();
    o.material?.dispose();
  });
  netGroup.clear();
  const ball = new THREE.SphereGeometry(0.2, 28, 20),
    L = net.sizes.length;
  nodes = net.sizes.map((n, l) =>
    Array.from({ length: n }, (_, j) => {
      const m = new THREE.Mesh(ball, new THREE.MeshStandardMaterial({ roughness: 0.4 })),
        a = (j / n) * 2 * Math.PI + 0.4,
        R = n === 1 ? 0 : n === 2 ? 0.9 : 0.55 + n * 0.13;
      m.position.set(-6 + (l * 8) / (L - 1), Math.cos(a) * R, Math.sin(a) * R);
      netGroup.add(m);
      return m;
    }),
  );
  const count = net.w.flat(2).length;
  edges = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(1, 1, 1, 8),
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.75 }),
    count,
  );
  edges.frustumCulled = false;
  netGroup.add(edges);
  draw();
}
const UP = new THREE.Vector3(0, 1, 0),
  dir = new THREE.Vector3(),
  mid = new THREE.Vector3(),
  q = new THREE.Quaternion(),
  sc = new THREE.Vector3();
function draw() {
  let k = 0;
  const sample = data[probe % data.length],
    act = net.forward(sample.x);
  net.w.forEach((L, l) =>
    L.forEach((row, j) =>
      row.forEach((w, i) => {
        const a = nodes[l][i].position,
          b = nodes[l + 1][j].position;
        dir.subVectors(b, a);
        const len = dir.length(),
          t = 0.006 + Math.min(0.075, Math.abs(w) * 0.022);
        q.setFromUnitVectors(UP, dir.normalize());
        M.compose(mid.addVectors(a, b).multiplyScalar(0.5), q, sc.set(t, len, t));
        edges.setMatrixAt(k, M);
        edges.setColorAt(k++, w > 0 ? PINK : TEAL);
      }),
    ),
  );
  edges.instanceMatrix.needsUpdate = true;
  edges.instanceColor.needsUpdate = true;
  act.forEach((A, l) =>
    A.forEach((v, j) => {
      const s = l === act.length - 1 ? v * 2 - 1 : Math.max(-1, Math.min(1, v));
      nodes[l][j].material.color.copy(PALE).lerp(s > 0 ? PINK : TEAL, Math.abs(s));
      nodes[l][j].scale.setScalar(0.85 + Math.abs(s) * 0.45);
    }),
  );
  const pos = land.geometry.attributes.position,
    c = land.geometry.attributes.color;
  for (let i = 0; i < pos.count; i++) {
    const p = net.predict([(pos.getX(i) / S) * 2, (pos.getZ(i) / S) * 2]);
    pos.setY(i, p * H);
    col.copy(PALE).lerp(p > 0.5 ? PINK : TEAL, Math.abs(p - 0.5) * 1.7);
    c.setXYZ(i, col.r, col.g, col.b);
  }
  pos.needsUpdate = c.needsUpdate = true;
  land.geometry.computeVertexNormals();
  data.forEach((d, i) => {
    M.makeTranslation(X + (d.x[0] * S) / 2, net.predict(d.x) * H - H / 2 + 0.07, (d.x[1] * S) / 2);
    dots.setMatrixAt(i, M);
    dots.setColorAt(i, d.y ? PINK : TEAL);
  });
  dots.instanceMatrix.needsUpdate = true;
  dots.instanceColor.needsUpdate = true;
  const t = net.evaluate(unseen);
  if (losses.at(-1)?.[0] !== net.step) losses.push([net.step, t.loss]);
  if (losses.length > 440) losses = losses.filter((_, i) => i % 2 === 0);
  $('acc').textContent = Math.round(t.accuracy * 100) + '%';
  $('loss').textContent = t.loss.toFixed(3);
  $('step').textContent = net.step.toLocaleString('en');
  const g = $('curve').getContext('2d'),
    top = Math.max(0.7, ...losses.map((x) => x[1])),
    end = Math.max(1, net.step);
  g.clearRect(0, 0, 440, 110);
  g.strokeStyle = '#33204a';
  g.lineWidth = 4;
  g.lineJoin = 'round';
  g.beginPath();
  for (const [s, v] of losses) g.lineTo(3 + (s / end) * 434, 105 - (v / top) * 98);
  g.stroke();
}
$('data').innerHTML = Object.keys(DATASETS)
  .map((n) => `<option>${n}</option>`)
  .join('');
for (const id of ['data', 'layers', 'width', 'act', 'noise']) $(id).onchange = reset;
$('reset').onclick = () => {
  reset();
  playing = true;
  $('play').textContent = 'Pause';
};
$('play').onclick = () => {
  playing = !playing;
  $('play').textContent = playing ? 'Pause' : 'Train';
};
function resize() {
  const w = innerWidth,
    h = innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  const wide = w > 900;
  camera.setViewOffset(w, h, 0, wide ? 20 : 10, w, h);
  camera.updateProjectionMatrix();
  const d = (15.2 / Math.min(1.45, camera.aspect)) * 1.55;
  camera.position.set(-d * 0.16, d * 0.34, d * 0.93);
  controls.target.set(0.6, 0, 0);
}
addEventListener('resize', resize);
resize();
reset();
let last = 0,
  probeAt = 0;
renderer.setAnimationLoop((t) => {
  if (playing && t - last > 50) {
    last = t;
    const end = performance.now() + 9;
    for (let i = 0; i < 6 && performance.now() < end; i++) net.train(data, +$('rate').value);
    if (t - probeAt > 900) {
      probeAt = t;
      probe++;
    }
    draw();
  }
  controls.update();
  renderer.render(scene, camera);
});
