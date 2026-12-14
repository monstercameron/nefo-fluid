// pool3d: a 3D pool faked from 2D learned-fluid slices, drawn as one screen-space liquid (three.js WebGPURenderer,
// WebGL2 fallback). Frames arrive over a WebSocket from server.py: every slice's particles (in-plane coordinate,
// height), compression (-1 = spray) and speed, plus the rigid objects.
// Liquid (adapted from viewer3d): occluders (objects, pool walls) and particle ellipsoids into a sphere-depth target,
// view-independent thickness (each ellipsoid adds |n.z| x its chord along the view / the overlap of the splats),
// bilateral depth smoothing, normals, refraction, Beer-Lambert absorption, Fresnel environment, specular, foam.
import * as THREE from 'three/webgpu';
import {
  Fn, texture, uv, vec2, vec3, vec4, float, uniform, select, exp, normalize, cross, dot, reflect, pow, max, min, mix,
  smoothstep, abs, clamp, positionView, positionWorld, normalView, pmremTexture, varyingProperty, sin, time,
  attribute, sqrt, screenUV, faceDirection, getViewPosition,
} from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ renderer, scene, lights
const timing = params.has('timing');   // ?timing: GPU time per frame in the HUD (WebGPU timestamp queries)
const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: params.has('webgl'), trackTimestamp: timing });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.prepend(renderer.domElement);
await renderer.init();
const isWebGPU = !!renderer.backend.isWebGPUBackend;
$('backend').textContent = isWebGPU ? 'WebGPU' : 'WebGL2 (fallback)';

const scene = new THREE.Scene();
const STUDIO = 0xdde2e6;
scene.background = new THREE.Color(STUDIO);
scene.fog = new THREE.Fog(STUDIO, 7, 16);
const pmrem = new THREE.PMREMGenerator(renderer);
const envTexture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environment = envTexture;
scene.environmentIntensity = 0.9;

const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.02, 80);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb9c1c8, 1.15));
const sun = new THREE.DirectionalLight(0xffffff, 2.0);
sun.position.set(-1.4, 3.4, 1.8);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -1.4, right: 1.4, top: 1.4, bottom: -1.4, near: 0.5, far: 8 });
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = 0.01;
scene.add(sun);
const rim = new THREE.DirectionalLight(0xffffff, 0.35);
rim.position.set(2.5, 1.2, -2.5);
scene.add(rim);

const ground = new THREE.Mesh(new THREE.CircleGeometry(12, 64),
  new THREE.MeshStandardMaterial({ color: 0xccd2d7, roughness: 0.95 }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.06;
ground.receiveShadow = true;
scene.add(ground);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.48;
controls.minDistance = 0.4;
controls.maxDistance = 9;

// ------------------------------------------------------------------ pool
const POOL_W = 1.6, POOL_D = 1.0, WALL_H = 0.5, WALL_T = 0.03, WATER_H = 0.28;
const INK = '#1e2a33';
const wallsGroup = new THREE.Group();   // opaque: drawn, and occlude the liquid
scene.add(wallsGroup);
const frameMaterial = new THREE.MeshStandardMaterial({ color: 0x2f3a43, metalness: 0.35, roughness: 0.45 });

function canvasTexture(w, h, draw, repeat) {
  const canvas = Object.assign(document.createElement('canvas'), { width: w, height: h });
  draw(canvas.getContext('2d'), w, h);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  if (repeat) { tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(...repeat); }
  return tex;
}

// inner walls: white acrylic ruled every 0.1 m so the water level reads
const ruler = (width) => canvasTexture(1024, Math.round(1024 * WALL_H / width), (g, w, h) => {
  g.fillStyle = '#f5f6f4'; g.fillRect(0, 0, w, h);
  g.font = `${Math.round(h * 0.06)}px Archivo, "Segoe UI", sans-serif`;
  for (let k = 1; k * 0.1 < WALL_H - 0.01; k++) {
    const y = h - (k * 0.1) / WALL_H * h;
    g.fillStyle = k % 5 === 0 ? '#7d8a94' : '#b9c3ca';
    g.fillRect(0, Math.round(y), w, 2);
    g.fillStyle = '#6b7882';
    g.fillText(`${(k / 10).toFixed(1)} m`, 10, y - 4);
  }
  g.setLineDash([18, 10]); g.strokeStyle = INK; g.lineWidth = 3;   // still-water level
  const yw = h - WATER_H / WALL_H * h;
  g.beginPath(); g.moveTo(0, yw); g.lineTo(w, yw); g.stroke();
});
const wallMaterial = (width) => new THREE.MeshStandardMaterial({ map: ruler(width), roughness: 0.85 });
function wall(w, h, d, x, y, z, material) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  mesh.position.set(x, y, z);
  mesh.receiveShadow = true;   // walls cast no shadow: the rim's shadow, refracted, streaks the pool floor
  wallsGroup.add(mesh);
  return mesh;
}
wall(POOL_W + 2 * WALL_T, WALL_H, WALL_T, 0, WALL_H / 2, -POOL_D / 2 - WALL_T / 2, wallMaterial(POOL_W));        // back
const sideMaterial = wallMaterial(POOL_D);
wall(WALL_T, WALL_H, POOL_D, -POOL_W / 2 - WALL_T / 2, WALL_H / 2, 0, sideMaterial);                               // left
wall(WALL_T, WALL_H, POOL_D, POOL_W / 2 + WALL_T / 2, WALL_H / 2, 0, sideMaterial);                                // right
const F = 0.014;   // graphite rim and base
for (const z of [-POOL_D / 2 - WALL_T / 2, POOL_D / 2 + WALL_T / 2]) wall(POOL_W + 2 * WALL_T + F, F, F, 0, WALL_H, z, frameMaterial);
for (const x of [-POOL_W / 2 - WALL_T / 2, POOL_W / 2 + WALL_T / 2]) wall(F, F, POOL_D + 2 * WALL_T, x, WALL_H, 0, frameMaterial);
for (const x of [-1, 1]) wall(F, WALL_H, F, x * (POOL_W / 2 + WALL_T / 2), WALL_H / 2, POOL_D / 2 + WALL_T / 2, frameMaterial);
wall(POOL_W + 2 * WALL_T + 0.06, 0.05, POOL_D + 2 * WALL_T + 0.06, 0, -0.035, 0, frameMaterial);                   // base
const glass = new THREE.Mesh(new THREE.BoxGeometry(POOL_W, WALL_H, 0.008),
  new THREE.MeshPhysicalMaterial({ color: 0xcfeaff, roughness: 0.04, transparent: true, opacity: 0.06, depthWrite: false }));
glass.position.set(0, WALL_H / 2, POOL_D / 2 + 0.004);
glass.renderOrder = 2;
scene.add(glass);

// floor: white tiles with moving caustic light (three crossing sine ridges) under the water
const tiles = canvasTexture(256, 256, (g, w, h) => {
  g.fillStyle = '#eef1f2'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#b8c2c9'; g.fillRect(0, 0, w, 4); g.fillRect(0, 0, 4, h);
}, [POOL_W / 0.1, POOL_D / 0.1]);
const floorMaterial = new THREE.MeshStandardNodeMaterial({ roughness: 0.6 });
const causticStrength = uniform(0.55);
floorMaterial.colorNode = Fn(() => {
  const p = positionWorld.xz.mul(14.0);
  const t = time.mul(0.9);
  const a = sin(p.x.add(p.y.mul(0.6)).add(t));
  const b = sin(p.y.mul(1.3).sub(p.x.mul(0.4)).sub(t.mul(1.2)));
  const c = sin(p.x.mul(0.7).add(p.y.mul(-1.1)).add(t.mul(0.7)).add(a.mul(0.8)));
  const ridge = pow(float(1).sub(abs(a.add(b).add(c)).div(3)), 7.0);
  return texture(tiles, uv()).rgb.mul(vec3(0.82, 0.9, 1.0)).add(vec3(0.75, 0.88, 1.0).mul(ridge).mul(causticStrength));
})();
const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(POOL_W, POOL_D), floorMaterial);
floorMesh.rotation.x = -Math.PI / 2;
floorMesh.receiveShadow = true;
scene.add(floorMesh);

// ------------------------------------------------------------------ objects
const objectsGroup = new THREE.Group();
scene.add(objectsGroup);
const beachBall = canvasTexture(512, 256, (g, w, h) => {
  const colors = ['#f5f6f4', '#1550b0', '#f5f6f4', '#2f3a43', '#f5f6f4', '#7fa7d9'];
  colors.forEach((c, i) => { g.fillStyle = c; g.fillRect((i * w) / colors.length, 0, w / colors.length + 1, h); });
  g.fillStyle = '#f5f6f4'; g.fillRect(0, 0, w, h * 0.08); g.fillRect(0, h * 0.92, w, h * 0.08);
});
const wood = canvasTexture(256, 256, (g, w, h) => {
  g.fillStyle = '#c9a26a'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 4; i++) {
    g.fillStyle = i % 2 ? '#bf9660' : '#d3ae78';
    g.fillRect(0, (i * h) / 4 + 3, w, h / 4 - 6);
    for (let k = 0; k < 14; k++) { g.fillStyle = 'rgba(110,75,40,0.18)'; g.fillRect(0, (i * h) / 4 + 6 + k * 4.3, w, 1); }
  }
  g.strokeStyle = '#6d4b28'; g.lineWidth = 14; g.strokeRect(7, 7, w - 14, h - 14);
  g.fillStyle = '#4a3420'; for (const [x, y] of [[20, 20], [w - 20, 20], [20, h - 20], [w - 20, h - 20]]) { g.beginPath(); g.arc(x, y, 5, 0, 7); g.fill(); }
});
const bark = canvasTexture(512, 128, (g, w, h) => {
  g.fillStyle = '#6e5137'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 70; i++) {
    g.fillStyle = `rgba(${40 + (i * 37) % 40},${28 + (i * 17) % 25},18,0.55)`;
    g.fillRect(0, (i * 53) % h, w, 1 + (i % 3));
  }
  g.fillStyle = '#d8bd8c'; g.fillRect(0, 0, 18, h); g.fillRect(w - 18, 0, 18, h);   // cut ends
});
const MATERIALS = {
  ball: new THREE.MeshPhysicalMaterial({ map: beachBall, roughness: 0.25, clearcoat: 0.8, clearcoatRoughness: 0.1 }),
  stone: new THREE.MeshStandardMaterial({ color: 0x59636b, roughness: 0.92 }),
  crate: new THREE.MeshStandardMaterial({ map: wood, roughness: 0.8 }),
  log: new THREE.MeshStandardMaterial({ map: bark, roughness: 0.9 }),
  pebble: new THREE.MeshStandardMaterial({ color: 0x6f7a82, roughness: 0.9 }),
  bead: new THREE.MeshPhysicalMaterial({ color: 0xf5f6f4, roughness: 0.2, clearcoat: 0.7 }),
};
function stoneGeometry(radius, seed) {   // a sphere with low-frequency bumps: reads as a pebble
  const geometry = new THREE.IcosahedronGeometry(radius, 3);
  const p = geometry.attributes.position, v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    const n = Math.sin(v.x * 3.1 + seed) * Math.sin(v.y * 2.7 + 2 * seed) * Math.sin(v.z * 3.7 + 3 * seed);
    v.multiplyScalar(radius * (1 + 0.07 * n));
    v.y *= 0.92;
    p.setXYZ(i, v.x, v.y, v.z);
  }
  geometry.computeVertexNormals();
  return geometry;
}
function objectMesh(o) {
  let geometry;
  if (o.shape === 'box') geometry = new THREE.BoxGeometry(2 * o.half[0], 2 * o.half[1], 2 * o.half[2]);
  else if (o.shape === 'capsule') geometry = new THREE.CapsuleGeometry(o.radius, 2 * o.half_len, 8, 20).rotateZ(Math.PI / 2);
  else if (o.kind === 'stone' || o.kind === 'pebble') geometry = stoneGeometry(o.radius, o.id % 7);
  else geometry = new THREE.SphereGeometry(o.radius, 32, 20);
  const mesh = new THREE.Mesh(geometry, MATERIALS[o.kind] ?? MATERIALS.stone);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.matrixAutoUpdate = false;
  mesh.userData = { prev: null, cur: null };
  return mesh;
}
const objects = new Map();   // id -> mesh
const m4 = new THREE.Matrix4(), qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
const va = new THREE.Vector3(), vb = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);
function poseOf(o) {
  m4.set(o.rot[0], o.rot[1], o.rot[2], 0, o.rot[3], o.rot[4], o.rot[5], 0, o.rot[6], o.rot[7], o.rot[8], 0, 0, 0, 0, 1);
  return { p: new THREE.Vector3(...o.pos), q: new THREE.Quaternion().setFromRotationMatrix(m4) };
}
function syncObjects(list) {
  const seen = new Set();
  for (const o of list) {
    seen.add(o.id);
    let mesh = objects.get(o.id);
    if (!mesh) { mesh = objectMesh(o); objects.set(o.id, mesh); objectsGroup.add(mesh); }
    mesh.userData.prev = mesh.userData.cur ?? poseOf(o);
    mesh.userData.cur = poseOf(o);
  }
  for (const [id, mesh] of objects) {
    if (!seen.has(id)) { objectsGroup.remove(mesh); mesh.geometry.dispose(); objects.delete(id); }
  }
}
function placeObjects(a) {
  for (const mesh of objects.values()) {
    const { prev, cur } = mesh.userData;
    va.lerpVectors(prev.p, cur.p, a);
    qa.slerpQuaternions(prev.q, cur.q, a);
    mesh.matrix.compose(va, qa, one);
  }
}

// ------------------------------------------------------------------ screen-space liquid
const fluidScene = new THREE.Scene();
const occluderScene = new THREE.Scene();
const surfaceScene = new THREE.Scene();   // surface view: the water mesh
const dropScene = new THREE.Scene();      // surface view: airborne drops
const TAPS = 8;
const BLUR_ITERATIONS = 2;

class Liquid {
  constructor() {
    const nearest = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false };
    this.sceneRT = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    this.depthA = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: true, ...nearest });
    this.depthB = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: false, ...nearest });
    this.thick = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false });
    this.sheetThick = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: false });   // surface view
    this.size = new THREE.Vector2();
    this.u = {
      texel: uniform(new THREE.Vector2(1, 1)),
      projScale: uniform(500),
      radius: uniform(0.017),
      smooth: uniform(3.5),
      absorb: uniform(1.0),
      sunDir: uniform(new THREE.Vector3(0, 1, 0)),
      cameraWorld: uniform(new THREE.Matrix4()),
      projInv: uniform(new THREE.Matrix4()),
      viewMatrix: uniform(new THREE.Matrix4()),
      refract: uniform(0.25),
      thickGain: uniform(1.0),
    };
    const u = this.u;
    // 1. depth: linear depth d = -z_view and the ray slope (x/d, y/d); w = 1 for liquid, 0 for occluders
    const depthOf = (w) => Fn(() => {
      const d = positionView.z.negate();
      return vec4(d, positionView.x.div(d), positionView.y.div(d), w);
    })();
    this.depthMaterial = new THREE.MeshBasicNodeMaterial();
    this.depthMaterial.fragmentNode = depthOf(1);
    this.occluderMaterial = new THREE.MeshBasicNodeMaterial();
    this.occluderMaterial.fragmentNode = depthOf(0);
    // 2. thickness (x, metres) and foam-weighted thickness (y): |n.z| x this splat's chord/overlap (instance colour y)
    this.thickMaterial = new THREE.MeshBasicNodeMaterial({
      transparent: true, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false,
    });
    this.thickMaterial.fragmentNode = Fn(() => {
      const c = varyingProperty('vec3', 'vInstanceColor');
      const w = abs(normalView.z).mul(c.y);
      return vec4(w, w.mul(c.x), 0, 1);
    })();
    // 3. bilateral depth smoothing over a world-size kernel (smooth x particle radius)
    const blur = (src, dir) => {
      const material = new THREE.NodeMaterial();
      material.fragmentNode = Fn(() => {
        const c = texture(src, uv());
        const d = c.x;
        const pixels = clamp(u.projScale.mul(u.radius).mul(u.smooth).div(max(d, 0.05)), 1.0, 64.0);
        const stepUV = dir.mul(u.texel).mul(pixels.div(TAPS));
        const sum = float(0).toVar();
        const weights = float(0).toVar();
        const rangeScale = u.radius.mul(u.smooth).mul(1.4);
        for (let i = -TAPS; i <= TAPS; i++) {
          const s = texture(src, uv().add(stepUV.mul(i)));
          const spatial = Math.exp(-(i * i) / (2 * (TAPS * 0.5) ** 2));
          const range = s.x.sub(d).div(rangeScale);
          const w = select(s.w.greaterThan(0.5), exp(range.mul(range).negate()).mul(spatial), float(0));
          sum.addAssign(s.x.mul(w));
          weights.addAssign(w);
        }
        return select(c.w.greaterThan(0.5), vec4(sum.div(max(weights, 1e-6)), c.y, c.z, c.w), c);
      })();
      return new THREE.QuadMesh(material);
    };
    this.blurH = blur(this.depthA.texture, vec2(1, 0));
    this.blurV = blur(this.depthB.texture, vec2(0, 1));
    // 4. composite
    const composite = new THREE.NodeMaterial();
    const depthTex = this.depthA.texture, sceneTex = this.sceneRT.texture, thickTex = this.thick.texture;
    // water seen at view position P with normal n through `thickness` metres: refraction, Beer-Lambert absorption,
    // Fresnel environment, sun specular, soft foam
    const shadeWater = (vUv, P, n, thickness, foamAmount, shift) => {
      const V = normalize(P.negate());
      const NdotV = max(dot(n, V), 0);
      // refraction, unless the offset sample lands on something in front of the water (an object above it, the rim)
      const shifted = vUv.add(shift);
      const there = texture(depthTex, shifted);
      const inFront = there.w.lessThan(0.5).and(there.x.greaterThan(0)).and(there.x.lessThan(P.z.negate()));
      const refracted = texture(sceneTex, select(inFront, vUv, shifted)).rgb;
      const sigma = vec3(14.0, 4.6, 1.7).mul(u.absorb);     // per metre: red goes first -> blue depths
      const transmit = exp(sigma.mul(thickness).negate());
      const scatter = vec3(0.008, 0.05, 0.21);
      const body = refracted.mul(transmit).add(scatter.mul(float(1).sub(transmit)));
      const R = reflect(V.negate(), n);
      const Rworld = u.cameraWorld.mul(vec4(R, 0)).xyz;
      const env = pmremTexture(envTexture, Rworld, float(0.03)).rgb.mul(0.85);
      const fresnel = float(0.02).add(float(0.98).mul(pow(float(1).sub(NdotV), 5)));
      const H = normalize(u.sunDir.add(V));
      const specular = pow(max(dot(n, H), 0), 380).mul(8.0);
      const water = mix(body, env, fresnel).add(specular);
      const foamLit = vec3(0.93, 0.96, 1.0).mul(dot(n, u.sunDir).mul(0.3).add(0.8));
      return mix(water, foamLit, foamAmount);
    };
    composite.fragmentNode = Fn(() => {
      const vUv = uv();
      const c = texture(depthTex, vUv);
      const background = texture(sceneTex, vUv);
      const position = (t) => vec3(t.y.mul(t.x), t.z.mul(t.x), t.x.negate());
      const P = position(c);
      const ox = vec2(u.texel.x, 0), oy = vec2(0, u.texel.y);
      const tr = texture(depthTex, vUv.add(ox)), tl = texture(depthTex, vUv.sub(ox));
      const tu = texture(depthTex, vUv.add(oy)), td = texture(depthTex, vUv.sub(oy));
      const dxr = position(tr).sub(P), dxl = P.sub(position(tl));
      const dyu = position(tu).sub(P), dyd = P.sub(position(td));
      const useR = tr.w.greaterThan(0.5).and(abs(dxr.z).lessThan(abs(dxl.z)).or(tl.w.lessThan(0.5)));
      const useU = tu.w.greaterThan(0.5).and(abs(dyu.z).lessThan(abs(dyd.z)).or(td.w.lessThan(0.5)));
      const n0 = normalize(cross(select(useR, dxr, dxl), select(useU, dyu, dyd)));
      const n = select(n0.z.lessThan(0), n0.negate(), n0);
      const th = texture(thickTex, vUv);
      const thickness = th.x;
      const foam = th.y.div(max(th.x, 1e-4));
      const liquid = shadeWater(vUv, P, n, thickness, smoothstep(0.12, 0.55, foam).mul(0.9),
        n.xy.mul(min(thickness, 0.5).mul(0.08).add(0.006)));
      const coverage = smoothstep(0.0, 0.004, thickness);
      return vec4(select(c.w.greaterThan(0.5), mix(background.rgb, liquid, coverage), background.rgb), 1);
    })();
    this.composite = new THREE.QuadMesh(composite);
    // ---- surface view: a closed water mesh (the height field from the slices, see Surface) instead of splats.
    // depth pass: (d, view normal x, y, 1 + foam); airborne drops are small spheres in the same pass
    this.surfDepthMaterial = new THREE.MeshBasicNodeMaterial();
    this.surfDepthMaterial.fragmentNode = Fn(() => {
      const n = normalize(normalView);
      return vec4(positionView.z.negate(), n.x, n.y, float(1).add(clamp(attribute('foam', 'float'), 0, 1)));
    })();
    this.dropDepthMaterial = new THREE.MeshBasicNodeMaterial();
    this.dropDepthMaterial.fragmentNode = Fn(() => {
      const n = normalize(normalView);
      return vec4(positionView.z.negate(), n.x, n.y, 1.25);
    })();
    // thickness: the exact chord through the closed mesh, sum over back faces of d minus sum over front faces of d,
    // each d stopped at the nearest occluder (objects, walls), so the water ends where an object begins
    const occluderDepth = this.depthA.texture;
    this.surfThickMaterial = new THREE.MeshBasicNodeMaterial({
      side: THREE.DoubleSide, transparent: true, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false,
    });
    this.surfThickMaterial.fragmentNode = Fn(() => {
      const o = texture(occluderDepth, screenUV);
      const stop = select(o.w.lessThan(0.5).and(o.x.greaterThan(0)), o.x, float(1e4));
      const d = min(positionView.z.negate(), stop);
      return vec4(d.mul(faceDirection).negate(), 0, 0, 1);
    })();
    const sheetTex = this.sheetThick.texture;
    const surfaceComposite = new THREE.NodeMaterial();
    surfaceComposite.fragmentNode = Fn(() => {
      const vUv = uv();
      const c = texture(depthTex, vUv);
      const background = texture(sceneTex, vUv);
      const ray = getViewPosition(vUv, float(0.5), u.projInv);
      const P = ray.mul(c.x.div(ray.z.negate()));
      const nxy = vec2(c.y, c.z);
      const n = normalize(vec3(nxy, sqrt(max(float(1).sub(dot(nxy, nxy)), 1e-4))));
      const thickness = max(texture(sheetTex, vUv).x.add(texture(thickTex, vUv).x), 0).mul(u.thickGain);
      const foam = clamp(c.w.sub(1), 0, 1);
      // refraction offset from the surface's tilt only (a level surface does not shift the floor), in screen space
      const nw = u.cameraWorld.mul(vec4(n, 0)).xyz;
      const tilt = u.viewMatrix.mul(vec4(nw.x, 0, nw.z, 0)).xy.mul(smoothstep(0.5, 0.8, nw.y));
      const shift = tilt.mul(min(thickness, 0.4).mul(u.refract)).mul(vec2(1, -1));
      const liquid = shadeWater(vUv, P, n, thickness, smoothstep(0.15, 0.85, foam).mul(0.65), shift);
      return vec4(select(c.w.greaterThan(0.5), liquid, background.rgb), 1);
    })();
    this.surfaceComposite = new THREE.QuadMesh(surfaceComposite);
  }

  resize() {
    renderer.getDrawingBufferSize(this.size);
    const w = Math.max(1, this.size.x), h = Math.max(1, this.size.y);
    if (this.sceneRT.width === w && this.sceneRT.height === h) return;
    this.sceneRT.setSize(w, h);
    this.depthA.setSize(w, h);
    this.depthB.setSize(w, h);
    this.thick.setSize(Math.ceil(w / 2), Math.ceil(h / 2));
    this.sheetThick.setSize(w, h);
    this.u.texel.value.set(1 / w, 1 / h);
  }

  // scene colour, then the occluders (objects, walls: depth only, w = 0) into depthA; returns the clear colour to restore
  begin() {
    this.resize();
    const u = this.u;
    u.projScale.value = this.size.y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    u.cameraWorld.value.copy(camera.matrixWorld);
    u.projInv.value.copy(camera.projectionMatrixInverse);
    u.viewMatrix.value.copy(camera.matrixWorldInverse);
    u.sunDir.value.copy(sun.position).normalize().transformDirection(camera.matrixWorldInverse);
    renderer.setRenderTarget(this.sceneRT);
    renderer.render(scene, camera);
    const clear = [renderer.getClearColor(new THREE.Color()), renderer.getClearAlpha()];
    renderer.setClearColor(0x000000, 0);
    occluderScene.add(objectsGroup, wallsGroup);
    occluderScene.overrideMaterial = this.occluderMaterial;
    renderer.setRenderTarget(this.depthA);
    renderer.render(occluderScene, camera);
    scene.add(objectsGroup, wallsGroup);
    return clear;
  }

  // surface view: the water mesh's exact thickness (read against the occluder depth), drops' thickness, then the
  // mesh and drops depth-tested against the occluders, then the composite
  renderSurface(thickGain) {
    const clear = this.begin();
    this.u.thickGain.value = thickGain;
    surfaceScene.overrideMaterial = this.surfThickMaterial;
    renderer.setRenderTarget(this.sheetThick);
    renderer.render(surfaceScene, camera);
    dropScene.overrideMaterial = this.thickMaterial;
    renderer.setRenderTarget(this.thick);
    renderer.render(dropScene, camera);
    renderer.autoClear = false;
    renderer.setRenderTarget(this.depthA);
    surfaceScene.overrideMaterial = this.surfDepthMaterial;
    renderer.render(surfaceScene, camera);
    dropScene.overrideMaterial = this.dropDepthMaterial;
    renderer.render(dropScene, camera);
    renderer.autoClear = true;
    renderer.setClearColor(...clear);
    renderer.setRenderTarget(null);
    this.surfaceComposite.render(renderer);
  }

  render(radius) {
    const [clear, clearAlpha] = this.begin();
    this.u.radius.value = radius;
    // the particles depth-tested against the occluders
    renderer.setRenderTarget(this.depthA);
    renderer.autoClear = false;
    fluidScene.overrideMaterial = this.depthMaterial;
    renderer.render(fluidScene, camera);
    renderer.autoClear = true;
    fluidScene.overrideMaterial = this.thickMaterial;
    renderer.setRenderTarget(this.thick);
    renderer.render(fluidScene, camera);
    for (let i = 0; i < BLUR_ITERATIONS; i++) {
      renderer.setRenderTarget(this.depthB);
      this.blurH.render(renderer);
      renderer.setRenderTarget(this.depthA);
      this.blurV.render(renderer);
    }
    renderer.setClearColor(clear, clearAlpha);
    renderer.setRenderTarget(null);
    this.composite.render(renderer);
  }
}

let liquid = null;
try { liquid = new Liquid(); } catch (error) { console.error('[pool3d] liquid view unavailable, using particles', error); }

// ------------------------------------------------------------------ particles
const f16 = (() => {
  const table = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    table[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return table;
})();
const JITTER = (() => {   // stable per-particle jitter
  let seed = 7;
  const a = new Float32Array(65536);
  for (let i = 0; i < a.length; i++) {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    a[i] = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  return a;
})();

const sphereGeometry = new THREE.SphereGeometry(1, 12, 8);
const sprayMaterial = new THREE.MeshStandardMaterial({ color: 0xe4572e, roughness: 0.35 });
const pointsMaterial = new THREE.MeshStandardMaterial({ roughness: 0.3 });
function instanced(geometry, material, capacity, target) {
  const mesh = new THREE.InstancedMesh(geometry, material, capacity);
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
  mesh.frustumCulled = false;
  mesh.count = 0;
  target.add(mesh);
  return mesh;
}
let capacity = 0, fluidMesh = null, sprayMesh = null, pointMesh = null, dropMesh = null;
function ensureMeshes(n) {
  if (capacity >= n) return;
  for (const [mesh, parent] of [[fluidMesh, fluidScene], [sprayMesh, scene], [pointMesh, scene], [dropMesh, dropScene]]) {
    if (mesh) { parent.remove(mesh); mesh.dispose(); }
  }
  capacity = Math.max(4096, Math.ceil(n * 1.25));
  fluidMesh = instanced(sphereGeometry, liquid?.depthMaterial ?? pointsMaterial, capacity, fluidScene);
  sprayMesh = instanced(sphereGeometry, sprayMaterial, capacity, scene);
  sprayMesh.instanceColor.array.fill(1);
  sprayMesh.castShadow = true;
  pointMesh = instanced(sphereGeometry, pointsMaterial, capacity, scene);
  pointMesh.castShadow = true;
  dropMesh = instanced(sphereGeometry, liquid?.dropDepthMaterial ?? pointsMaterial, capacity, dropScene);
}

const deep = new THREE.Color(0x1550b0), foamColor = new THREE.Color(0xdfeaf5), cool = new THREE.Color(0x7fa7d9);
let prev = null, cur = null, arrival = 0, interval = 1 / 60;

function writeParticles(alpha, liquidView, thickGain) {
  if (!cur) return 0;
  const h = cur.header;
  ensureMeshes(cur.n);
  const useAlpha = prev && prev.n === cur.n ? alpha : 1;
  const p0 = (prev && prev.n === cur.n ? prev : cur).pos, p1 = cur.pos;
  const fm = fluidMesh.instanceMatrix.array, fc = fluidMesh.instanceColor.array;
  const sm = sprayMesh.instanceMatrix.array;
  const pm = pointMesh.instanceMatrix.array, pc = pointMesh.instanceColor.array;
  const cross = h.families.length > 1;
  const view = new THREE.Vector3().subVectors(controls.target, camera.position).normalize();
  let fi = 0, si = 0, pi = 0, base = 0, radius = 0;
  for (const fam of h.families) {
    const s = fam.spacing, band = fam.band, axisZ = fam.axis === 'z';
    const r = 1.1 * s, half = 0.62 * band;   // ellipsoid: r in the slice plane, half the band (+ overlap) across it
    radius = r;
    // view-independent thickness: chord through the splat centre along the view / splat overlap (volume ratio)
    const dIn = axisZ ? view.x : view.z, dFix = axisZ ? view.z : view.x;
    const chord = 2 / Math.sqrt((dIn * dIn + view.y * view.y) / (r * r) + (dFix * dFix) / (half * half));
    const overlap = (4 / 3) * Math.PI * r * r * half / (s * s * band) * (cross ? 2 : 1);
    const weight = (chord / overlap) * thickGain;
    const sx = axisZ ? r : half, sz = axisZ ? half : r;
    const extent = fam.band * fam.slices;
    for (let sl = 0; sl < fam.slices; sl++) {
      const plane = fam.planes[sl];
      // the outermost slices' splats stop at the pool walls
      const across = Math.min(half, extent / 2 - Math.abs(plane) - 0.004);
      const sxs = axisZ ? sx : across, szs = axisZ ? across : sz;
      const tint = (sl % 2 ? 0.55 : 0.15) + (axisZ ? 0 : 0.3);   // particles view: alternate slices, cross family lighter
      for (let i = 0; i < fam.n; i++) {
        const k = base + i;
        const a = p0[2 * k] + (p1[2 * k] - p0[2 * k]) * useAlpha + fam.origin;
        const y = p0[2 * k + 1] + (p1[2 * k + 1] - p0[2 * k + 1]) * useAlpha;
        const wx = axisZ ? a : plane, wz = axisZ ? plane : a;
        const c = cur.comp[k], v = cur.speed[k];
        if (!liquidView) {
          const o = 16 * pi;
          const ps = 0.7 * s;
          pm[o] = ps; pm[o + 1] = 0; pm[o + 2] = 0; pm[o + 3] = 0; pm[o + 4] = 0; pm[o + 5] = ps; pm[o + 6] = 0; pm[o + 7] = 0;
          pm[o + 8] = 0; pm[o + 9] = 0; pm[o + 10] = ps; pm[o + 11] = 0;
          pm[o + 12] = wx + (axisZ ? 0 : (JITTER[k & 65535] - 0.5) * band * 0.8);
          pm[o + 13] = y; pm[o + 14] = wz + (axisZ ? (JITTER[k & 65535] - 0.5) * band * 0.8 : 0); pm[o + 15] = 1;
          const col = c < 0 ? [0.78, 0.1, 0.03] : [deep.r + (cool.r - deep.r) * tint, deep.g + (cool.g - deep.g) * tint, deep.b + (cool.b - deep.b) * tint];
          pc[3 * pi] = col[0]; pc[3 * pi + 1] = col[1]; pc[3 * pi + 2] = col[2];
          pi++;
          continue;
        }
        if (c < 0) {   // spray: a small orange drop, jittered within the band
          const o = 16 * si++, d = 0.45 * s;
          sm[o] = d; sm[o + 1] = 0; sm[o + 2] = 0; sm[o + 3] = 0; sm[o + 4] = 0; sm[o + 5] = d; sm[o + 6] = 0; sm[o + 7] = 0;
          sm[o + 8] = 0; sm[o + 9] = 0; sm[o + 10] = d; sm[o + 11] = 0;
          const j = (JITTER[k & 65535] - 0.5) * band * 0.8;
          sm[o + 12] = wx + (axisZ ? 0 : j); sm[o + 13] = y; sm[o + 14] = wz + (axisZ ? j : 0); sm[o + 15] = 1;
          continue;
        }
        const speedFoam = Math.min(1, Math.max(0, (v - 1.4) / 2.5));
        const compFoam = Math.min(1, Math.max(0, (c - 0.012) / 0.035));
        const o = 16 * fi;
        fm[o] = sxs; fm[o + 1] = 0; fm[o + 2] = 0; fm[o + 3] = 0; fm[o + 4] = 0; fm[o + 5] = r; fm[o + 6] = 0; fm[o + 7] = 0;
        fm[o + 8] = 0; fm[o + 9] = 0; fm[o + 10] = szs; fm[o + 11] = 0;
        fm[o + 12] = wx; fm[o + 13] = y; fm[o + 14] = wz; fm[o + 15] = 1;
        fc[3 * fi] = Math.sqrt(Math.max(speedFoam, compFoam)); fc[3 * fi + 1] = weight; fc[3 * fi + 2] = 0;
        fi++;
      }
      base += fam.n;
    }
  }
  fluidMesh.count = liquidView ? fi : 0;
  sprayMesh.count = liquidView ? si : 0;
  pointMesh.count = liquidView ? 0 : pi;
  dropMesh.count = 0;
  for (const mesh of [fluidMesh, sprayMesh, pointMesh, dropMesh]) { mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true; }
  return radius;
}

// ------------------------------------------------------------------ water surface (the default view)
// The free surface is close to a height field here, so the surface view draws one closed water mesh instead of
// splats. Every wall (slice) of the sim gives a 1D surface profile along its plane: per column, its bulk water height
// (non-spray particle count x s^2 / column width, each particle split between its two nearest columns), clamped,
// columns under a floating object filled from their flanks, a median of 5, a Gaussian along the wall, then an adaptive EMA in time (jitter of a fraction of a spacing is averaged
// over `calm` frames, a real wave or splash is followed at once). The profiles are blended toward their neighbour
// walls (`blend`) and interpolated across them with Catmull-Rom: one family of parallel walls gives P(x, z) from a 1D
// stack; a cross-hatch (walls along x and along z) gives the transfinite (Gordon) surface Pz + Px - Pzx over the
// lattice. Particles well above the surface are drawn as small water drops.
const EDGE = 0.002;                   // the water mesh sits this far inside the walls and above the floor
const MAX_RISE = 0.1;                 // the surface never rises more than this above still water (splashes are drops)
const SURF_NX = 161, SURF_NZ = 81;    // top grid vertices across width (x, 1 cm) and depth (z, 1.25 cm)

// signed distance from (x, y, z) to an object at world matrix elements e (bodies.py shapes; capsules along local x)
function bodyDistance(o, e, x, y, z) {
  const dx = x - e[12], dy = y - e[13], dz = z - e[14];
  if (o.shape === 'sphere') return Math.hypot(dx, dy, dz) - o.radius;
  const qx = e[0] * dx + e[1] * dy + e[2] * dz, qy = e[4] * dx + e[5] * dy + e[6] * dz, qz = e[8] * dx + e[9] * dy + e[10] * dz;
  if (o.shape === 'capsule') return Math.hypot(qx - Math.max(-o.half_len, Math.min(o.half_len, qx)), qy, qz) - o.radius;
  const ax = Math.abs(qx) - o.half[0], ay = Math.abs(qy) - o.half[1], az = Math.abs(qz) - o.half[2];
  return Math.hypot(Math.max(ax, 0), Math.max(ay, 0), Math.max(az, 0)) + Math.min(Math.max(ax, ay, az), 0);
}
function median5(a, b, c, d, e) {
  const lo1 = Math.min(a, b), hi1 = Math.max(a, b), lo2 = Math.min(c, d), hi2 = Math.max(c, d);
  const x = Math.max(lo1, lo2), y = Math.min(hi1, hi2);   // the median of 5 is the median of {x, y, e}
  return Math.max(Math.min(x, y), Math.min(Math.max(x, y), e));
}
const bodyBound = (o) => (o.shape === 'box' ? Math.hypot(...o.half) : o.radius + o.half_len);

// Catmull-Rom weights of position v (in plane units, clamped to the planes) over planes 0..S-1: [i0..i3, w0..w3]
function splineWeights(v, S) {
  const t0 = Math.min(Math.max(v, 0), S - 1), i = Math.min(Math.floor(t0), Math.max(S - 2, 0)), t = t0 - i;
  const idx = [i - 1, i, i + 1, i + 2].map((k) => Math.min(Math.max(k, 0), S - 1));
  const t2 = t * t, t3 = t2 * t;
  return [idx, [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2]];
}

class WallProfiles {   // the surface profiles of one family of walls
  constructor(fam) {
    this.key = `${fam.axis}:${fam.slices}:${fam.n}:${fam.spacing}`;
    this.S = fam.slices;
    this.colw = fam.spacing;
    this.nc = Math.ceil(fam.width / this.colw);
    this.H = new Float32Array(this.S * this.nc);       // filtered surface height per wall and column
    this.F = new Float32Array(this.S * this.nc);       // filtered foam
    this.fresh = true;
    const n = this.nc;
    this.top = new Float32Array(n); this.foam = new Float32Array(n); this.mask = new Uint8Array(n); this.vol = new Float32Array(n);
    this.a = new Float32Array(n); this.b = new Float32Array(n);
  }

  update(fam, pos, comp, speed, base, objectList, knobs) {
    const { S, nc, colw, top, foam, mask, vol, a, b } = this;
    const s = fam.spacing, axisZ = fam.axis === 'z';
    const sigma = knobs.smooth, radius = Math.ceil(3 * sigma);
    const kernel = Array.from({ length: 2 * radius + 1 }, (_, k) => (sigma > 0 ? Math.exp(-((k - radius) ** 2) / (2 * sigma * sigma)) : k === radius ? 1 : 0));
    const baseRate = 1 / (1 + knobs.calm);
    for (let sl = 0; sl < S; sl++) {
      top.fill(-1); foam.fill(0); mask.fill(0); vol.fill(0);
      const off = base + sl * fam.n;
      for (let i = 0; i < fam.n; i++) {
        const k = off + i;
        if (comp[k] < 0) continue;
        const c = Math.min(nc - 1, Math.max(0, Math.floor(pos[2 * k] / colw)));
        if (pos[2 * k + 1] > top[c]) top[c] = pos[2 * k + 1];
        const u = Math.min(Math.max(pos[2 * k] / colw - 0.5, 0), nc - 1), c0 = Math.min(Math.floor(u), nc - 2), t = u - c0;
        vol[c0] += 1 - t; vol[c0 + 1] += t;   // bulk count, split between the two nearest columns
      }
      for (let i = 0; i < fam.n; i++) {   // foam of the particles near the top of their column
        const k = off + i;
        if (comp[k] < 0) continue;
        const c = Math.min(nc - 1, Math.max(0, Math.floor(pos[2 * k] / colw)));
        if (pos[2 * k + 1] < top[c] - 2 * s) continue;
        const f = Math.max(Math.min(1, Math.max(0, (speed[k] - 1.4) / 2.5)), Math.min(1, Math.max(0, (comp[k] - 0.012) / 0.035)));
        if (f > foam[c]) foam[c] = f;
      }
      // columns an object passes through (its cross-section at its centre height) are filled from their flanks: the
      // slice's water is pushed out of the object, and the free surface is the water line around it
      const plane = fam.planes[sl], H = this.H, row = sl * nc;
      for (const o of objectList) {
        const mesh = objects.get(o.id);
        if (!mesh) continue;
        const e = mesh.matrix.elements, bound = bodyBound(o);
        const cIn = axisZ ? e[12] : e[14], cFix = axisZ ? e[14] : e[12];
        const fixed = Math.min(Math.max(cFix, plane - fam.band / 2), plane + fam.band / 2);
        if (Math.abs(fixed - cFix) > bound) continue;
        const c0 = Math.max(0, Math.floor((cIn - bound - fam.origin) / colw)), c1 = Math.min(nc - 1, Math.floor((cIn + bound - fam.origin) / colw));
        for (let c = c0; c <= c1; c++) {
          const w = fam.origin + (c + 0.5) * colw, y = e[13];
          if (y - bound > (this.fresh ? WATER_H : H[row + c]) + s) continue;   // still in the air
          const d = axisZ ? bodyDistance(o, e, w, y, fixed) : bodyDistance(o, e, fixed, y, w);
          if (d < 0.5 * s) mask[c] = 1;
        }
      }
      // raw surface: the column's bulk water height (count x s^2 / column width), so a splash crown or a thrown sheet
      // adds only its little volume and is drawn as drops; clamped; columns under objects filled linearly
      let last = -1;
      for (let c = 0; c <= nc; c++) {
        const ok = c < nc && !mask[c];
        if (c < nc && ok) a[c] = Math.min(vol[c] * (s * s) / colw, WATER_H + MAX_RISE);
        if (!ok && c < nc) continue;
        if (c - last > 1) {
          const left = last >= 0 ? a[last] : c < nc ? a[c] : WATER_H, right = c < nc ? a[c] : left;
          for (let g = last + 1; g < c; g++) a[g] = left + (right - left) * ((g - last) / (c - last));
        }
        last = c;
      }
      // median of 5, then the Gaussian along the wall
      for (let c = 0; c < nc; c++) b[c] = median5(a[Math.max(c - 2, 0)], a[Math.max(c - 1, 0)], a[c], a[Math.min(c + 1, nc - 1)], a[Math.min(c + 2, nc - 1)]);
      for (let c = 0; c < nc; c++) {
        let sum = 0, wsum = 0;
        for (let k = -radius; k <= radius; k++) {
          const j = c + k;
          if (j < 0 || j >= nc) continue;
          sum += kernel[k + radius] * b[j]; wsum += kernel[k + radius];
        }
        const target = sum / wsum, idx = row + c;
        if (this.fresh) { H[idx] = target; this.F[idx] = foam[c]; continue; }
        const rate = Math.min(1, baseRate + Math.abs(target - H[idx]) / (6 * s));
        H[idx] += rate * (target - H[idx]);
        this.F[idx] += (foam[c] > this.F[idx] ? 0.35 : 0.04) * (foam[c] - this.F[idx]);
      }
    }
    this.fresh = false;
  }

  // the walls' heights blended toward their neighbours (into Hb), and the column interpolation at the grid's
  // vertex coordinates `along` (in-plane world coordinates): rows [S][along] of height and foam
  rows(fam, blend, along) {
    const { S, nc, colw, H, F } = this;
    if (!this.Hb) this.Hb = new Float32Array(S * nc);
    const Hb = this.Hb;
    for (let sl = 0; sl < S; sl++) for (let c = 0; c < nc; c++) {
      const own = H[sl * nc + c];
      const nb = S < 2 ? own : sl === 0 ? H[nc + c] : sl === S - 1 ? H[(S - 2) * nc + c] : 0.5 * (H[(sl - 1) * nc + c] + H[(sl + 1) * nc + c]);
      Hb[sl * nc + c] = own + blend * (nb - own);
    }
    if (!this.layout || this.layout.along !== along) {
      const c0 = new Int32Array(along.length), c1 = new Int32Array(along.length), t = new Float32Array(along.length);
      along.forEach((w, r) => {
        const u = (w - fam.origin) / colw - 0.5;
        c0[r] = Math.min(Math.max(Math.floor(u), 0), nc - 1); c1[r] = Math.min(c0[r] + 1, nc - 1);
        t[r] = Math.min(Math.max(u - c0[r], 0), 1);
      });
      this.layout = { along, c0, c1, t, h: new Float32Array(S * along.length), f: new Float32Array(S * along.length) };
    }
    const { c0, c1, t, h, f } = this.layout, R = along.length;
    for (let sl = 0; sl < S; sl++) for (let r = 0; r < R; r++) {
      h[sl * R + r] = Hb[sl * nc + c0[r]] * (1 - t[r]) + Hb[sl * nc + c1[r]] * t[r];
      f[sl * R + r] = F[sl * nc + c0[r]] * (1 - t[r]) + F[sl * nc + c1[r]] * t[r];
    }
    return { h, f, R };
  }

  // height of wall sl at in-plane world coordinate w (blended rows not needed: crossings and drops)
  heightAt(fam, sl, w) {
    const u = (w - fam.origin) / this.colw - 0.5, c0 = Math.min(Math.max(Math.floor(u), 0), this.nc - 1);
    const c1 = Math.min(c0 + 1, this.nc - 1), t = Math.min(Math.max(u - c0, 0), 1);
    return this.H[sl * this.nc + c0] * (1 - t) + this.H[sl * this.nc + c1] * t;
  }
}

class Surface {
  constructor() {
    const NX = SURF_NX, NZ = SURF_NZ;
    this.xs = Float32Array.from({ length: NX }, (_, i) => -POOL_W / 2 + EDGE + (i / (NX - 1)) * (POOL_W - 2 * EDGE));
    this.zs = Float32Array.from({ length: NZ }, (_, j) => -POOL_D / 2 + EDGE + (j / (NZ - 1)) * (POOL_D - 2 * EDGE));
    const count = NX * NZ + 4 * NX + 4 * NZ + 4;
    const pos = new Float32Array(3 * count), nor = new Float32Array(3 * count), foam = new Float32Array(count);
    const index = [];
    let v = 0;
    const put = (x, y, z, nx, ny, nz) => { pos.set([x, y, z], 3 * v); nor.set([nx, ny, nz], 3 * v); return v++; };
    for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) put(this.xs[i], WATER_H, this.zs[j], 0, 1, 0);
    for (let j = 0; j < NZ - 1; j++) for (let i = 0; i < NX - 1; i++) {
      const a = j * NX + i, b = a + NX, c = a + 1, d = b + 1;
      index.push(a, b, c, c, b, d);
    }
    this.skirts = [];   // the four sides: a top row that follows the surface edge, a bottom row on the floor
    const skirt = (tops, nx, nz, flip) => {
      const first = v, m = tops.length;
      for (const t of tops) put(pos[3 * t], WATER_H, pos[3 * t + 2], nx, 0, nz);
      for (const t of tops) put(pos[3 * t], EDGE, pos[3 * t + 2], nx, 0, nz);
      for (let i = 0; i < m - 1; i++) {
        const T = first + i, B = first + m + i;
        if (flip) index.push(B, T, B + 1, T, T + 1, B + 1); else index.push(B, B + 1, T, T, B + 1, T + 1);
      }
      this.skirts.push({ first, tops });
    };
    const row = (j) => Array.from({ length: NX }, (_, i) => j * NX + i);
    const col = (i) => Array.from({ length: NZ }, (_, j) => j * NX + i);
    skirt(row(NZ - 1), 0, 1, false);   // front (the glass)
    skirt(row(0), 0, -1, true);        // back
    skirt(col(0), -1, 0, false);       // left
    skirt(col(NX - 1), 1, 0, true);    // right
    const [x0, x1, z0, z1] = [this.xs[0], this.xs[NX - 1], this.zs[0], this.zs[NZ - 1]];
    const p00 = put(x0, EDGE, z0, 0, -1, 0), p10 = put(x1, EDGE, z0, 0, -1, 0), p01 = put(x0, EDGE, z1, 0, -1, 0), p11 = put(x1, EDGE, z1, 0, -1, 0);
    index.push(p00, p10, p01, p10, p11, p01);
    const g = new THREE.BufferGeometry();
    for (const [name, array, size] of [['position', pos, 3], ['normal', nor, 3], ['foam', foam, 1]]) {
      g.setAttribute(name, new THREE.BufferAttribute(array, size).setUsage(THREE.DynamicDrawUsage));
    }
    g.setIndex(index);
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, WATER_H, 0), 1.2);
    this.geometry = g;
    this.mesh = new THREE.Mesh(g, liquid?.surfDepthMaterial);
    this.mesh.frustumCulled = false;
    surfaceScene.add(this.mesh);
    this.y = new Float32Array(NX * NZ);
    this.f = new Float32Array(NX * NZ);
    this.walls = new Map();   // family axis -> WallProfiles
  }

  profiles(fam) {
    const key = `${fam.axis}:${fam.slices}:${fam.n}:${fam.spacing}`;
    let p = this.walls.get(fam.axis);
    if (!p || p.key !== key) { p = new WallProfiles(fam); this.walls.set(fam.axis, p); }
    return p;
  }

  // per family: the stack interpolation of its walls at every grid vertex (P_z or P_x); with two families, minus the
  // tensor interpolation of the crossing heights (Gordon surface)
  update(families, pos, comp, speed, objectList, knobs) {
    const NX = SURF_NX, y = this.y, f = this.f;
    let base = 0;
    const parts = [];
    for (const fam of families) {
      const p = this.profiles(fam);
      p.update(fam, pos, comp, speed, base, objectList, knobs);
      parts.push({ fam, p });
      base += fam.slices * fam.n;
    }
    y.fill(0); f.fill(0);
    for (const { fam, p } of parts) {
      const axisZ = fam.axis === 'z', along = axisZ ? this.xs : this.zs, across = axisZ ? this.zs : this.xs;
      const { h, f: fr, R } = p.rows(fam, knobs.blend, along);
      for (let q = 0; q < across.length; q++) {
        const v = (across[q] - fam.planes[0]) / fam.band;
        const [idx, w] = splineWeights(v, fam.slices);
        const t = Math.min(Math.max(v, 0), fam.slices - 1), l0 = Math.min(Math.floor(t), fam.slices - 1);
        const l1 = Math.min(l0 + 1, fam.slices - 1), lt = t - l0;
        const r0 = idx[0] * R, r1 = idx[1] * R, r2 = idx[2] * R, r3 = idx[3] * R, f0 = l0 * R, f1 = l1 * R;
        for (let r = 0; r < R; r++) {
          const k = axisZ ? q * NX + r : r * NX + q;
          y[k] += w[0] * h[r0 + r] + w[1] * h[r1 + r] + w[2] * h[r2 + r] + w[3] * h[r3 + r];
          const fm = fr[f0 + r] * (1 - lt) + fr[f1 + r] * lt;
          if (fm > f[k]) f[k] = fm;
        }
      }
    }
    if (parts.length === 2) {
      const [pz, px] = parts[0].fam.axis === 'z' ? parts : [parts[1], parts[0]];
      const Sx = px.fam.slices, Sz = pz.fam.slices;
      const C = Array.from({ length: Sx }, (_, i) => Float32Array.from(pz.fam.planes, (zp, j) =>
        0.5 * (pz.p.heightAt(pz.fam, j, px.fam.planes[i]) + px.p.heightAt(px.fam, i, zp))));
      const cz = Array.from({ length: Sx }, () => new Float32Array(this.zs.length));
      for (let q = 0; q < this.zs.length; q++) {
        const [idx, w] = splineWeights((this.zs[q] - pz.fam.planes[0]) / pz.fam.band, Sz);
        for (let i = 0; i < Sx; i++) cz[i][q] = w[0] * C[i][idx[0]] + w[1] * C[i][idx[1]] + w[2] * C[i][idx[2]] + w[3] * C[i][idx[3]];
      }
      for (let r = 0; r < NX; r++) {
        const [idx, w] = splineWeights((this.xs[r] - px.fam.planes[0]) / px.fam.band, Sx);
        for (let q = 0; q < this.zs.length; q++) y[q * NX + r] -= w[0] * cz[idx[0]][q] + w[1] * cz[idx[1]][q] + w[2] * cz[idx[2]][q] + w[3] * cz[idx[3]][q];
      }
    }
    this.write();
  }

  write() {
    const NX = SURF_NX, NZ = SURF_NZ, y = this.y;
    const pos = this.geometry.attributes.position.array, nor = this.geometry.attributes.normal.array;
    const foam = this.geometry.attributes.foam.array;
    const dx = this.xs[1] - this.xs[0], dz = this.zs[1] - this.zs[0];
    for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) {
      const k = j * NX + i;
      const h = Math.max(y[k], 2 * EDGE);
      pos[3 * k + 1] = h;
      foam[k] = this.f[k];
      const i0 = i > 0 ? i - 1 : i, i1 = i < NX - 1 ? i + 1 : i, j0 = j > 0 ? j - 1 : j, j1 = j < NZ - 1 ? j + 1 : j;
      const hx = (y[j * NX + i1] - y[j * NX + i0]) / (dx * (i1 - i0)), hz = (y[j1 * NX + i] - y[j0 * NX + i]) / (dz * (j1 - j0));
      const inv = 1 / Math.sqrt(hx * hx + 1 + hz * hz);
      nor[3 * k] = -hx * inv; nor[3 * k + 1] = inv; nor[3 * k + 2] = -hz * inv;
    }
    for (const { first, tops } of this.skirts) {
      for (let i = 0; i < tops.length; i++) { pos[3 * (first + i) + 1] = pos[3 * tops[i] + 1]; foam[first + i] = foam[tops[i]]; }
    }
    for (const name of ['position', 'normal', 'foam']) this.geometry.attributes[name].needsUpdate = true;
  }
}

const AIRBORNE = 2.0;   // a particle this many spacings above its wall's filtered surface is drawn as a drop
let surface = null, ipos = new Float32Array(0);
function writeSurface(alpha, knobs) {
  if (!cur || !liquid) return;
  surface ??= new Surface();
  const h = cur.header;
  ensureMeshes(cur.n);
  const useAlpha = prev && prev.n === cur.n ? alpha : 1, p0 = (prev && prev.n === cur.n ? prev : cur).pos, p1 = cur.pos;
  if (ipos.length < 2 * cur.n) ipos = new Float32Array(2 * cur.n);
  for (let i = 0; i < 2 * cur.n; i++) ipos[i] = p0[i] + (p1[i] - p0[i]) * useAlpha;
  if (surface.frame !== h.frame) {   // the filters step once per sim frame, whatever the display rate
    surface.frame = h.frame;
    surface.update(h.families, cur.pos, cur.comp, cur.speed, h.objects, knobs);
  }
  const dm = dropMesh.instanceMatrix.array, dc = dropMesh.instanceColor.array;
  let di = 0, base = 0;
  for (const fam of h.families) {
    const prof = surface.profiles(fam), s = fam.spacing, r = knobs.drop * s, axisZ = fam.axis === 'z';
    for (let sl = 0; sl < fam.slices; sl++) {
      const plane = fam.planes[sl];
      for (let i = 0; i < fam.n; i++) {
        const k = base + sl * fam.n + i, a = ipos[2 * k], y = ipos[2 * k + 1];
        const c = Math.min(prof.nc - 1, Math.max(0, Math.floor(a / prof.colw)));
        if (y < prof.H[sl * prof.nc + c] + AIRBORNE * s) continue;
        const j = (JITTER[k & 65535] - 0.5) * fam.band * 0.8, o = 16 * di;
        dm.fill(0, o, o + 16);
        dm[o] = dm[o + 5] = dm[o + 10] = r; dm[o + 15] = 1;
        dm[o + 12] = axisZ ? a + fam.origin : plane + j; dm[o + 13] = y; dm[o + 14] = axisZ ? plane + j : a + fam.origin;
        dc[3 * di] = 0; dc[3 * di + 1] = 2 * r; dc[3 * di + 2] = 0;
        di++;
      }
    }
    base += fam.slices * fam.n;
  }
  dropMesh.count = di;
  fluidMesh.count = sprayMesh.count = pointMesh.count = 0;
  for (const mesh of [dropMesh, fluidMesh, sprayMesh, pointMesh]) { mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true; }
}

// ------------------------------------------------------------------ socket
let socket = null, serverConfig = null, hello = null;

function parseFrame(buffer) {
  const dv = new DataView(buffer);
  const hl = dv.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, hl)).replace(/\0+$/, ''));   // some frames pad with NUL
  const n = header.n, off = 4 + hl;
  const pos = new Float32Array(buffer, off, 2 * n);
  const ch = new Uint16Array(buffer, off + 8 * n, n), sh = new Uint16Array(buffer, off + 10 * n, n);
  const comp = new Float32Array(n), speed = new Float32Array(n);
  for (let i = 0; i < n; i++) { comp[i] = f16[ch[i]]; speed[i] = f16[sh[i]]; }
  return { header, n, pos, comp, speed };
}

function setConn(state) { $('conn').textContent = state; $('conn').className = `state-${state}`; }

function connect() {
  setConn('connecting');
  socket = new WebSocket(`ws://${location.host}/ws`);
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => setConn('connected');
  socket.onclose = () => { setConn('disconnected'); setTimeout(connect, 1000); };
  socket.onerror = () => {};
  socket.onmessage = (event) => {
    if (typeof event.data === 'string') {
      const msg = JSON.parse(event.data);
      if (msg.type === 'hello') { hello = msg; fillStatic(msg); }
      if (msg.config) applyConfig(msg.config);
      return;
    }
    const frame = parseFrame(event.data);
    const now = performance.now() / 1000;
    if (cur && frame.header.frame > cur.header.frame && frame.n === cur.n) {
      interval = 0.8 * interval + 0.2 * Math.min(Math.max(now - arrival, 1 / 240), 1.0);
      prev = cur;
    } else prev = null;
    cur = frame;
    arrival = now;
    syncObjects(frame.header.objects);
  };
}
const send = (obj) => { if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(obj)); };

// ------------------------------------------------------------------ controls
function options(sel, items) {
  sel.innerHTML = '';
  for (const [value, text] of items) {
    const o = document.createElement('option');
    o.value = value; o.textContent = text;
    sel.appendChild(o);
  }
}
const KIND_NAMES = { ball: 'Ball', stone: 'Stone', crate: 'Crate', log: 'Log' };
const SAVED = 'nefo-pool3d-2';   // -2: the surface view and its settings (older saved views no longer apply)
const saved = (() => { try { return JSON.parse(localStorage.getItem(SAVED)) || {}; } catch { return {}; } })();
let kind = saved.kind ?? 'ball';

function fillStatic(msg) {
  options($('slices-sel'), msg.slices.map((s) => [s, `${s}`]));
  options($('xslices'), msg.xslices.map((s) => [s, `${s}`]));
  options($('particles'), msg.particles.map((c) => [c, c.toLocaleString()]));
  options($('K'), msg.iterations.map((k) => [k, `K=${k}`]));
  options($('checkpoint'), msg.checkpoints.map((c) => [c, c.replace(/^runs\//, '').replace(/\/weights\.pt$/, '')]));
  const box = $('kinds');
  box.innerHTML = '';
  if (!msg.kinds.includes(kind)) kind = msg.kinds[0];
  for (const k of msg.kinds) {
    const b = document.createElement('button');
    b.textContent = KIND_NAMES[k] ?? k;
    b.dataset.kind = k;
    b.setAttribute('aria-pressed', String(k === kind));
    b.onclick = () => { kind = k; for (const x of box.children) x.setAttribute('aria-pressed', String(x.dataset.kind === k)); savePage(); };
    box.appendChild(b);
  }
}

function applyConfig(c) {
  serverConfig = c;
  $('slices-sel').value = String(c.slices);
  $('xslices').value = String(c.xslices);
  $('particles').value = String(c.particles);
  $('K').value = String(c.K);
  $('checkpoint').value = c.checkpoint;
  $('rate').value = String(c.rate);
  $('crosshatch').checked = c.crosshatch;
  $('xslices').disabled = $('xcoupling').disabled = $('xhead').disabled = !c.crosshatch;
  $('rain').checked = c.rain;
  $('pause').textContent = c.paused ? 'Resume' : 'Pause';
  for (const id of ['coupling', 'xcoupling', 'xhead', 'xsph']) { $(id).value = c[id]; $(`${id}-out`).textContent = Number(c[id]).toFixed(2); }
}

const setNum = (id, key) => { $(id).onchange = (e) => send({ cmd: 'set', [key]: Number(e.target.value) }); };
setNum('slices-sel', 'slices'); setNum('xslices', 'xslices'); setNum('particles', 'particles'); setNum('K', 'K'); setNum('rate', 'rate');
$('checkpoint').onchange = (e) => send({ cmd: 'set', checkpoint: e.target.value });
$('crosshatch').onchange = (e) => send({ cmd: 'set', crosshatch: e.target.checked });
$('rain').onchange = (e) => send({ cmd: 'set', rain: e.target.checked });
$('pause').onclick = () => send({ cmd: 'set', paused: !serverConfig?.paused });
$('clear').onclick = () => send({ cmd: 'clear' });
$('reset').onclick = () => send({ cmd: 'reset' });
for (const id of ['coupling', 'xcoupling', 'xhead', 'xsph']) {
  $(id).oninput = (e) => { $(`${id}-out`).textContent = Number(e.target.value).toFixed(2); };
  $(id).onchange = (e) => send({ cmd: 'set', [id]: Number(e.target.value) });
}
// page options persist in localStorage; the server keeps its own config in pool3d/state.json
const VIEW_DEFAULTS = { view: 'surface', smooth: 1.5, calm: 4, blend: 0.3, drop: 0.6, absorb: 1.0, thick: 1.0 };
const SPLAT_SMOOTH = 3.5;   // the splats view's bilateral smoothing (x particle radius)
function savePage() {
  localStorage.setItem(SAVED, JSON.stringify({
    kind, ...Object.fromEntries(VIEW_KEYS.map((id) => [id, id === 'view' ? $(id).value : Number($(id).value)])),
    camera: camera.position.toArray(), target: controls.target.toArray() }));
}
const VIEW_KEYS = Object.keys(VIEW_DEFAULTS);
for (const id of VIEW_KEYS) {
  const el = $(id);
  el.value = saved[id] ?? VIEW_DEFAULTS[id];
  if (el.value === '') el.value = VIEW_DEFAULTS[id];   // a saved value this page no longer offers
  const out = $(`${id}-out`);
  const show = () => { if (out) out.textContent = Number(el.value).toFixed(2); };
  show();
  el.addEventListener('input', show);
  el.addEventListener('change', savePage);
}
if (!liquid) { $('view').value = 'particles'; $('view').disabled = true; }
for (const id of ['smooth', 'calm', 'blend', 'drop']) $(id).closest('label').hidden = $('view').value !== 'surface';
$('view').addEventListener('change', () => { for (const id of ['smooth', 'calm', 'blend', 'drop']) $(id).closest('label').hidden = $('view').value !== 'surface'; });
function freeRegion() {   // the larger screen area the panels leave open: below both panels, or between them
  const hud = $('hud').getBoundingClientRect(), panel = $('controls').getBoundingClientRect();
  const below = { x: 0, y: Math.max(hud.bottom, panel.bottom) + 8, w: innerWidth };
  below.h = innerHeight - below.y;
  const between = { x: hud.right + 8, y: 0, w: panel.left - hud.right - 16, h: innerHeight };
  const best = below.w * below.h > between.w * between.h ? below : between;
  return best.w > 240 && best.h > 240 ? best : { x: 0, y: 0, w: innerWidth, h: innerHeight };
}
function frameCamera(keepView) {   // centre the open screen area on the pool and fit the pool into it
  const region = freeRegion();
  camera.setViewOffset(innerWidth, innerHeight, innerWidth / 2 - (region.x + region.w / 2),
    innerHeight / 2 - (region.y + region.h / 2), innerWidth, innerHeight);
  if (keepView) return;
  const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
  const tanH = t * region.w / innerHeight, tanV = t * region.h / innerHeight;
  controls.target.set(0, 0.12, 0);
  camera.position.set(0.32, 0.8, 1).normalize().multiplyScalar(Math.max(1.0 / tanH, 0.72 / tanV)).add(controls.target);
}
if (saved.camera && saved.target) {
  camera.position.fromArray(saved.camera);
  controls.target.fromArray(saved.target);
  frameCamera(true);
} else frameCamera(false);
controls.update();
addEventListener('keydown', (e) => { if (e.key === 'f') { frameCamera(false); controls.update(); savePage(); } });
controls.addEventListener('end', savePage);

// ------------------------------------------------------------------ click to drop
const raycaster = new THREE.Raycaster();
const waterPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -WATER_H);
const pointer = new THREE.Vector2();
const marker = new THREE.Group();
const ring = new THREE.Mesh(new THREE.RingGeometry(0.05, 0.062, 48),
  new THREE.MeshBasicMaterial({ color: 0x1e2a33, transparent: true, opacity: 0.75, depthTest: false }));
ring.rotation.x = -Math.PI / 2;
const dropLine = new THREE.Mesh(new THREE.CylinderGeometry(0.0025, 0.0025, 0.8 - WATER_H, 6),
  new THREE.MeshBasicMaterial({ color: 0x1e2a33, transparent: true, opacity: 0.35, depthTest: false }));
dropLine.position.y = (0.8 - WATER_H) / 2;
marker.add(ring, dropLine);
marker.renderOrder = 5;
marker.visible = false;
scene.add(marker);

function poolHit(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const p = raycaster.ray.intersectPlane(waterPlane, new THREE.Vector3());
  if (!p || Math.abs(p.x) > POOL_W / 2 - 0.02 || Math.abs(p.z) > POOL_D / 2 - 0.02) return null;
  return p;
}
let down = null;
renderer.domElement.addEventListener('pointerdown', (e) => { if (e.button === 0) down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
renderer.domElement.addEventListener('pointermove', (e) => {
  const p = poolHit(e);
  marker.visible = !!p;
  if (p) marker.position.copy(p);
});
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!down || e.button !== 0) return;
  const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y), dt = performance.now() - down.t;
  down = null;
  if (moved > 6 || dt > 500) return;
  const p = poolHit(e);
  if (p) send({ cmd: 'drop', kind, x: p.x, z: p.z });
});
renderer.domElement.addEventListener('pointerleave', () => { marker.visible = false; });

// ------------------------------------------------------------------ HUD
let frames = 0, fps = 0, fpsSince = performance.now(), hudSince = 0, gpuMs = 0, gpuLast = 0;
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '-' : Number(v).toFixed(d));
function updateHud() {
  $('fps').textContent = `${fps.toFixed(0)} fps${timing ? `, ${gpuMs.toFixed(2)} ms GPU` : ''}`;
  if (!cur) return;
  const h = cur.header;
  const fams = h.families;
  $('slices').textContent = fams.map((f) => `${f.slices} × ${f.n.toLocaleString()}${f.axis === 'x' ? ' across' : ''}`).join(' + ');
  $('total').textContent = `${h.n.toLocaleString()} total`;
  $('simms').textContent = h.sim_ms === null ? '-' : `${fmt(h.sim_ms)} ms`;
  $('budget').innerHTML = h.budget_pct === null ? '-'
    : `<span class="${h.budget_pct > 100 ? 'warn' : ''}">${fmt(h.budget_pct, 0)}% of the 4 ms budget</span>`;
  $('stepms').textContent = h.step_ms === null ? '-' : `${fmt(h.step_ms)} ms (K=${h.config.K})`;
  const target = h.config.rate;
  $('speed').innerHTML = h.config.paused ? 'paused'
    : `<span class="${h.realtime < 0.95 * target ? 'warn' : ''}">${fmt(h.realtime * 100, 0)}% of real time</span>`;
  $('spray').innerHTML = `<span class="${h.spray > 0.02 ? 'warn' : ''}">${fmt(100 * h.spray, 1)}%</span>`;
  const floating = h.objects.filter((o) => o.sub > 0.02 && o.sub < 0.98).length;
  $('objects').textContent = `${h.objects.length}${h.objects.length ? ` (${floating} floating)` : ''}`;
  $('simtime').textContent = `${fmt(h.t, 1)} s`;
  $('note').textContent = h.note || '';
}

// ------------------------------------------------------------------ loop
function render() {
  const now = performance.now();
  frames++;
  if (now - fpsSince >= 1000) { fps = (frames * 1000) / (now - fpsSince); frames = 0; fpsSince = now; }
  controls.update();
  const mode = liquid ? $('view').value : 'particles';
  const paused = cur?.header.config.paused;
  const a = paused ? 1 : Math.min(1, (now / 1000 - arrival) / interval);
  placeObjects(a);
  causticStrength.value = 0.55;
  if (liquid) liquid.u.absorb.value = Number($('absorb').value);
  if (mode === 'surface') {
    writeSurface(a, { smooth: Number($('smooth').value), calm: Number($('calm').value), blend: Number($('blend').value),
      drop: Number($('drop').value) });
    liquid.renderSurface(Number($('thick').value));
  } else if (mode === 'splats') {
    const radius = writeParticles(a, true, Number($('thick').value)) || 0.017;
    liquid.u.smooth.value = SPLAT_SMOOTH;
    liquid.render(radius);
  } else {
    writeParticles(a, false, 1);
    renderer.setRenderTarget(null);
    renderer.render(scene, camera);
  }
  if (timing) renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER).then((ms) => { if (ms > 0) { gpuMs += 0.05 * (ms - gpuMs); gpuLast = ms; } });
  if (now - hudSince > 250) { hudSince = now; updateHud(); }
}

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  frameCamera(true);
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

if (params.has('debug')) window.pool3d = { renderer, camera, controls, liquid, frameCamera, render, gpu: () => gpuLast, surface: () => surface };   // ?debug: scripted shots (render() works while the tab is hidden)
connect();
renderer.setAnimationLoop(render);
