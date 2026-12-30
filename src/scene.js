// The network and its landscape in 3D. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { css } from './page.js';

const N = 40, // squares along one side of the landscape
  S = 4.4, // its width
  H = 2.2, // its height
  X = 5.4, // its place
  UP = new THREE.Vector3(0, 1, 0);

/** Throws when the browser cannot draw in 3D. */
export function makeScene(canvas, { onNeuron, valueAt }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene(),
    camera = new THREE.PerspectiveCamera(34, 1, 0.1, 200),
    controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 7;
  controls.maxDistance = 60;
  controls.enablePan = false;
  scene.add(new THREE.HemisphereLight('#fff', '#8d86a0', 2.6));
  const sun = new THREE.DirectionalLight('#fff', 1.4);
  sun.position.set(3, 9, 5);
  scene.add(sun);
  const colours = { one: new THREE.Color(), zero: new THREE.Color(), pale: new THREE.Color(), mark: new THREE.Color() };
  function paint() {
    colours.one.set(css('--one'));
    colours.zero.set(css('--zero'));
    colours.pale.set(css('--middle'));
    colours.mark.set(css('--mark'));
  }
  paint();
  const land = new THREE.Mesh(
    new THREE.PlaneGeometry(S, S, N, N),
    new THREE.MeshStandardMaterial({ vertexColors: true, side: 2, roughness: 0.75 }),
  );
  land.geometry.rotateX(-Math.PI / 2);
  land.geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array((N + 1) ** 2 * 3), 3));
  land.position.set(X, -H / 2, 0);
  scene.add(land);
  const dots = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.065, 12, 8),
    new THREE.MeshStandardMaterial({ roughness: 0.5 }),
    400,
  );
  dots.frustumCulled = false;
  scene.add(dots);
  const group = new THREE.Group(),
    ring = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.035, 10, 48), new THREE.MeshBasicMaterial());
  scene.add(group, ring);
  ring.visible = false;
  let nodes = [],
    edges;
  const M = new THREE.Matrix4(),
    col = new THREE.Color(),
    dir = new THREE.Vector3(),
    mid = new THREE.Vector3(),
    q = new THREE.Quaternion(),
    size = new THREE.Vector3();

  function build(net) {
    group.traverse((o) => {
      o.geometry?.dispose();
      o.material?.dispose();
    });
    group.clear();
    const ball = new THREE.SphereGeometry(0.2, 28, 20),
      L = net.sizes.length;
    nodes = net.sizes.map((n, l) =>
      Array.from({ length: n }, (_, j) => {
        const m = new THREE.Mesh(ball, new THREE.MeshStandardMaterial({ roughness: 0.4 })),
          a = (j / n) * 2 * Math.PI + 0.4,
          R = n === 1 ? 0 : n === 2 ? 0.9 : 0.55 + n * 0.13;
        m.position.set(-6 + (l * 8) / (L - 1), Math.cos(a) * R, Math.sin(a) * R);
        m.userData = { layer: l, index: j };
        group.add(m);
        return m;
      }),
    );
    edges = new THREE.InstancedMesh(
      new THREE.CylinderGeometry(1, 1, 1, 8),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.8 }),
      net.w.flat(2).length,
    );
    edges.frustumCulled = false;
    group.add(edges);
  }
  /** outputs: what every neuron gives for one point. value(x, y): height of the landscape, from 0 to 1. */
  function draw(net, outputs, points, value, chosen) {
    let k = 0;
    net.w.forEach((L, l) =>
      L.forEach((row, j) =>
        row.forEach((w, i) => {
          const a = nodes[l][i].position,
            b = nodes[l + 1][j].position,
            t = 0.006 + Math.min(0.075, Math.abs(w) * 0.022);
          dir.subVectors(b, a);
          const len = dir.length();
          q.setFromUnitVectors(UP, dir.normalize());
          M.compose(mid.addVectors(a, b).multiplyScalar(0.5), q, size.set(t, len, t));
          edges.setMatrixAt(k, M);
          edges.setColorAt(k++, w > 0 ? colours.one : colours.zero);
        }),
      ),
    );
    edges.instanceMatrix.needsUpdate = edges.instanceColor.needsUpdate = true;
    outputs?.forEach((A, l) =>
      A.forEach((v, j) => {
        const s = l === outputs.length - 1 ? v * 2 - 1 : Math.max(-1, Math.min(1, v));
        nodes[l][j].material.color.copy(colours.pale).lerp(s > 0 ? colours.one : colours.zero, Math.abs(s));
        nodes[l][j].scale.setScalar(0.85 + Math.abs(s) * 0.45);
      }),
    );
    const pos = land.geometry.attributes.position,
      c = land.geometry.attributes.color;
    for (let i = 0; i < pos.count; i++) {
      const p = value((pos.getX(i) / S) * 2, (-pos.getZ(i) / S) * 2);
      pos.setY(i, p * H);
      col.copy(colours.pale).lerp(p > 0.5 ? colours.one : colours.zero, Math.min(1, Math.abs(p - 0.5) * 1.7));
      c.setXYZ(i, col.r, col.g, col.b);
    }
    pos.needsUpdate = c.needsUpdate = true;
    land.geometry.computeVertexNormals();
    dots.count = Math.min(400, points.length);
    points.slice(0, 400).forEach((d, i) => {
      M.makeTranslation(X + (d.x[0] * S) / 2, value(...d.x) * H - H / 2 + 0.07, (-d.x[1] * S) / 2);
      dots.setMatrixAt(i, M);
      dots.setColorAt(i, d.y ? colours.one : colours.zero);
    });
    dots.instanceMatrix.needsUpdate = true;
    if (dots.instanceColor) dots.instanceColor.needsUpdate = true;
    ring.visible = !!chosen;
    if (chosen) {
      ring.position.copy(nodes[chosen.layer][chosen.index].position);
      ring.material.color.copy(colours.mark);
    }
  }
  function home() {
    const d = (15.6 / Math.min(1.75, camera.aspect)) * 1.62;
    camera.position.set(-d * 0.16, d * 0.36, d * 0.92);
    controls.target.set(0.9, 0, 0);
  }
  function resize() {
    const { width, height } = canvas.parentElement.getBoundingClientRect();
    if (!width || !height) return;
    const before = camera.aspect;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (Math.abs(before - camera.aspect) > 0.15) home();
  }
  new ResizeObserver(resize).observe(canvas.parentElement);
  resize();
  home();

  const ray = new THREE.Raycaster();
  let down;
  canvas.addEventListener('pointerdown', (e) => (down = [e.clientX, e.clientY]));
  canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) return;
    const box = canvas.getBoundingClientRect();
    ray.setFromCamera(
      new THREE.Vector2(((e.clientX - box.x) / box.width) * 2 - 1, 1 - ((e.clientY - box.y) / box.height) * 2),
      camera,
    );
    // A ball is small on a phone, so a press close to one counts too.
    let best = null,
      near = e.pointerType === 'touch' ? 0.55 : 0.32;
    for (const m of nodes.flat()) {
      const far = ray.ray.distanceToPoint(m.position);
      if (far < near) [best, near] = [m, far];
    }
    onNeuron(best ? { ...best.userData } : null);
  });
  canvas.addEventListener('keydown', (e) => {
    const turn = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key],
      zoom = { '+': 0.9, '=': 0.9, '-': 1.1 }[e.key];
    if (!turn && !zoom) return;
    e.preventDefault();
    const at = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    if (turn) {
      at.theta += turn[0];
      at.phi = Math.max(0.1, Math.min(3, at.phi + turn[1]));
    } else at.radius = Math.max(7, Math.min(60, at.radius * zoom));
    camera.position.setFromSpherical(at).add(controls.target);
  });
  return {
    build,
    draw,
    paint,
    home,
    render() {
      controls.update();
      ring.quaternion.copy(camera.quaternion);
      renderer.render(scene, camera);
    },
    picture: () => canvas,
  };
}
