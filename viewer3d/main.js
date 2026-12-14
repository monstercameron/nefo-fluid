// Live 3D view of the learned 2D fluid: three.js WebGPURenderer (WebGL2 backend fallback), frames over a WebSocket.
// The sim is 2D (x = width, y = height) and is drawn in a thin slab: 1-4 glass tanks side by side, one per model.
// Views: "surface" (default) is one implicit liquid body per tank: a 2D density field built on the GPU each frame from
// the particles (splat -> blur -> jump-flood signed distance + medial thickness), shaped through the slab and
// sphere-traced in a fragment shader (refraction onto the ruled back panel, absorption and depth-lit scattering,
// Fresnel softbox reflection, sun specular, caustics, foam, meniscus, depth written). "splats" is the older screen-space surface (sphere-depth + thickness
// targets, bilateral depth smoothing, normals from depth); "particles" draws instanced spheres.
import * as THREE from 'three/webgpu';
import {
  Fn, texture, uv, vec2, vec3, vec4, float, uniform, select, exp, normalize, cross, dot, reflect, pow, max, min, mix,
  smoothstep, abs, clamp, positionView, normalView, pmremTexture, varyingProperty, Loop, If, Break, Discard, refract,
  length, fract, floor as floorNode, log2, sqrt, cameraPosition, positionWorld, cameraViewMatrix, cameraNear, cameraFar,
  viewZToPerspectiveDepth, depth, cos, sin, time, mx_noise_float, screenUV, color,
} from 'three/tsl';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { installObjects, updateObjects, dropItem } from './objects.js';   // objects (drop tool)
import { installScenarios, scenarioMessage, updateScenarios } from './scenarios_client.js';   // scenarios

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ renderer, scene, lights
const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: params.has('webgl'), trackTimestamp: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;   // keeps the water's teal saturated (AgX greys it)
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.prepend(renderer.domElement);
await renderer.init();
const isWebGPU = !!renderer.backend.isWebGPUBackend;
const backendName = isWebGPU ? 'WebGPU' : 'WebGL2 (fallback)';
$('backend').textContent = backendName;
console.info(`[viewer3d] renderer backend: ${backendName}`);

const scene = new THREE.Scene();
const STUDIO = 0xd2d8dc;   // cool light-grey studio: a soft gradient (#e9edf0 above, #b9c1c7 below), fog in between
scene.background = new THREE.Color(STUDIO);
scene.backgroundNode = mix(color(0xb9c1c7), color(0xe9edf0), screenUV.y.oneMinus());
scene.fog = new THREE.Fog(STUDIO, 7, 16);
const pmrem = new THREE.PMREMGenerator(renderer);
const envTexture = pmrem.fromScene(softboxEnvironment(), 0.02).texture;
scene.environment = envTexture;
scene.environmentIntensity = 0.9;

const camera = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 0.02, 80);
camera.position.set(0.35, 0.85, 2.7);

scene.add(new THREE.HemisphereLight(0xeef4fa, 0x7f8990, 0.7));
const sun = new THREE.DirectionalLight(0xfff4e6, 2.2);   // key: above, front left
sun.position.set(-1.2, 3, 2);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -4.5; sun.shadow.camera.right = 4.5;
sun.shadow.camera.top = 3; sun.shadow.camera.bottom = -3;
sun.shadow.camera.near = 0.5; sun.shadow.camera.far = 10;
sun.shadow.bias = -0.0006;
sun.shadow.normalBias = 0.01;
scene.add(sun);
const rim = new THREE.DirectionalLight(0xdcecff, 1.4);   // back light: the rim on the surface and the glass
rim.position.set(0, 2.2, -2.5);
scene.add(rim);

const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 64),
  new THREE.MeshStandardMaterial({ color: 0xa3abb1, roughness: 0.95, metalness: 0.0 }));
floor.rotation.x = -Math.PI / 2;
floor.position.y = -0.031;
floor.receiveShadow = true;
scene.add(floor);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.22, 0);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 0.3;
controls.maxDistance = 16;

// ------------------------------------------------------------------ tanks
const TANK_HEIGHT = 1.1;
const SLAB_DEPTH = 0.1;
const GLASS = 0.008;
const TANK_GAP = 0.32;
const glassMaterial = new THREE.MeshPhysicalMaterial({
  color: 0xcfeaff, metalness: 0, roughness: 0.04, transparent: true, opacity: 0.045, depthWrite: false,
  specularIntensity: 0.35, ior: 1.5,
});
const glassEdgeMaterial = glassMaterial.clone();   // glass seen edge-on reads green
glassEdgeMaterial.color.set(0x9fd4c8);
glassEdgeMaterial.opacity = 0.09;
const frameMaterial = new THREE.MeshStandardMaterial({ color: 0x2f3a43, metalness: 0.35, roughness: 0.45 });
const INK = '#1e2a33', RULE = '#b9c3ca', RULE_STRONG = '#7d8a94';

// Back panel: white acrylic ruled every 0.1 m (heavier every 0.5 m), labelled on the left, so the height of the
// water can be read against the dashed rest level.
function rulerTexture(width) {
  const px = 1600, H = Math.round(px * TANK_HEIGHT / (width + 2 * GLASS));
  const canvas = Object.assign(document.createElement('canvas'), { width: px, height: H });
  const g = canvas.getContext('2d');
  g.fillStyle = '#f5f6f4';
  g.fillRect(0, 0, px, H);
  const toY = (y) => (TANK_HEIGHT - GLASS - y) / TANK_HEIGHT * H;
  g.font = `${Math.round(H * 0.026)}px Archivo, "Segoe UI", sans-serif`;
  g.textBaseline = 'bottom';
  for (let k = 1; k * 0.1 < TANK_HEIGHT - 0.02; k++) {
    const y = toY(k * 0.1), strong = k % 5 === 0;
    g.fillStyle = strong ? RULE_STRONG : RULE;
    g.fillRect(0, Math.round(y), px, strong ? 3 : 2);
    g.fillStyle = '#6b7882';
    g.fillText(`${(k / 10).toFixed(1)} m`, 14, y - 4);
  }
  for (let k = 1; k * 0.05 < TANK_HEIGHT - 0.02; k += 2) {   // short ticks at the half decimetres
    const y = Math.round(toY(k * 0.05));
    g.fillStyle = RULE;
    g.fillRect(0, y, 36, 2);
    g.fillRect(px - 36, y, 36, 2);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function dashTexture() {
  const canvas = Object.assign(document.createElement('canvas'), { width: 64, height: 8 });
  const g = canvas.getContext('2d');
  g.fillStyle = INK;
  g.fillRect(0, 0, 40, 8);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
const DASH = dashTexture();
const waterMaterial = new THREE.MeshPhysicalMaterial({
  color: 0xffffff, metalness: 0, roughness: 0.06, transparent: true, opacity: 0.9,
  clearcoat: 0.6, clearcoatRoughness: 0.05, specularIntensity: 0.8, ior: 1.33,
});
const shadowOnlyMaterial = new THREE.MeshBasicNodeMaterial({ colorWrite: false, depthWrite: false });
const sphereGeometry = new THREE.SphereGeometry(1, 14, 10);
const fluidGeometry = new THREE.SphereGeometry(1, 12, 8);

function makeTank(width) {
  const group = new THREE.Group();
  const depth = SLAB_DEPTH + 2 * GLASS;
  const box = (w, h, d, x, y, z, material = glassMaterial) => {
    const thin = Math.min(w, h, d), axis = [w, h, d].indexOf(thin);   // a pane: its thin faces are its edges
    const faces = [0, 1, 2].flatMap((k) => (k === axis ? [material, material] : [glassEdgeMaterial, glassEdgeMaterial]));
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material === glassMaterial ? faces : material);
    mesh.position.set(x, y, z);
    mesh.renderOrder = material === glassMaterial ? 2 : 0;
    group.add(mesh);
    return mesh;
  };
  const W = width + 2 * GLASS;
  box(W, TANK_HEIGHT, GLASS, 0, TANK_HEIGHT / 2 - GLASS, depth / 2);             // front
  const ruler = rulerTexture(width);
  const back = box(W, TANK_HEIGHT, GLASS, 0, TANK_HEIGHT / 2 - GLASS, -depth / 2,   // back: ruled white panel
    new THREE.MeshStandardMaterial({ map: ruler, roughness: 0.85 }));
  back.receiveShadow = true;
  group.userData.ruler = ruler;   // the liquid surface refracts this panel
  box(GLASS, TANK_HEIGHT, depth, -width / 2 - GLASS / 2, TANK_HEIGHT / 2 - GLASS, 0);   // left
  box(GLASS, TANK_HEIGHT, depth, width / 2 + GLASS / 2, TANK_HEIGHT / 2 - GLASS, 0);    // right
  box(W, GLASS, depth, 0, -GLASS / 2, 0);                                         // floor
  const f = 0.012;   // metal frame on the edges and a base
  for (const z of [-depth / 2, depth / 2]) {
    for (const x of [-W / 2, W / 2]) box(f, TANK_HEIGHT + f, f, x, TANK_HEIGHT / 2 - GLASS, z, frameMaterial);
    box(W + f, f, f, 0, TANK_HEIGHT - GLASS, z, frameMaterial);
    box(W + f, f, f, 0, -GLASS, z, frameMaterial);
  }
  const base = box(W + 0.06, 0.022, depth + 0.06, 0, -GLASS - 0.012, 0, frameMaterial);
  base.receiveShadow = true;
  group.traverse((o) => { if (o.isMesh && o.material === frameMaterial) o.castShadow = true; });
  // rest level: where this much water lies once settled (placed per frame from the particle count), printed on the
  // front glass so it stays crisp and unrefracted; a short tick beside it marks the current mean level
  const dash = DASH.clone();
  dash.repeat.set(width / 0.03, 1);
  const rest = new THREE.Mesh(new THREE.PlaneGeometry(width, 0.004),
    new THREE.MeshBasicMaterial({ map: dash, transparent: true, depthWrite: false }));
  rest.position.z = depth / 2 + 0.0006;
  rest.renderOrder = 3;
  rest.visible = false;
  group.add(rest);
  group.userData.rest = rest;
  const tick = new THREE.Mesh(new THREE.PlaneGeometry(0.035, 0.004), new THREE.MeshBasicMaterial({ color: INK }));
  tick.position.set(-width / 2 - GLASS - 0.0175, 0, depth / 2 + 0.0006);
  tick.renderOrder = 3;
  tick.visible = false;
  group.add(tick);
  group.userData.tick = tick;
  return group;
}

// ------------------------------------------------------------------ screen-space liquid
const fluidScene = new THREE.Scene();
const TAPS = 7;               // bilateral taps per side
const BLUR_ITERATIONS = 2;    // separable H+V passes

class Liquid {
  constructor() {
    const nearest = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false };
    this.sceneRT = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
    this.depthA = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: true, ...nearest });
    this.depthB = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: false, ...nearest });
    this.thick = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false });
    this.size = new THREE.Vector2();
    this.u = {
      texel: uniform(new THREE.Vector2(1, 1)),
      projScale: uniform(500),            // pixels per metre at 1 m
      radius: uniform(0.0133),            // fluid particle radius (m)
      thickScale: uniform(0.03),          // accumulated thickness units -> metres
      sunDir: uniform(new THREE.Vector3(0, 1, 0)),     // view space
      cameraWorld: uniform(new THREE.Matrix4()),
    };
    const u = this.u;

    // 1. sphere depth: linear depth d = -z_view and the per-pixel ray slope (x/d, y/d), so the smoothed depth alone
    //    gives back the view-space position without any screen-orientation convention
    this.depthMaterial = new THREE.MeshBasicNodeMaterial();
    this.depthMaterial.fragmentNode = Fn(() => {
      const d = positionView.z.negate();
      return vec4(d, positionView.x.div(d), positionView.y.div(d), 1);
    })();
    // 2. additive thickness (x) and foam-weighted thickness (y); foam per particle rides in the instance colour
    this.thickMaterial = new THREE.MeshBasicNodeMaterial({
      transparent: true, blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false,
    });
    this.thickMaterial.fragmentNode = Fn(() => {
      const w = abs(normalView.z);
      const foam = varyingProperty('vec3', 'vInstanceColor').x;
      return vec4(w, w.mul(foam), 0, 1);
    })();
    // 3. bilateral depth smoothing, kernel scaled by the projected particle radius
    const blur = (src, dir) => {
      const material = new THREE.NodeMaterial();
      material.fragmentNode = Fn(() => {
        const c = texture(src, uv());
        const d = c.x;
        const pixels = clamp(u.projScale.mul(u.radius).mul(1.6).div(max(d, 0.05)), 1.0, 48.0);
        const stepUV = dir.mul(u.texel).mul(pixels.div(TAPS));
        const sum = float(0).toVar();
        const weights = float(0).toVar();
        for (let i = -TAPS; i <= TAPS; i++) {
          const s = texture(src, uv().add(stepUV.mul(i)));
          const spatial = Math.exp(-(i * i) / (2 * (TAPS * 0.5) ** 2));
          const range = s.x.sub(d).div(u.radius.mul(2.5));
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
    // 4. composite: normals from smoothed depth, refraction, Beer-Lambert absorption, Fresnel env reflection,
    //    specular, foam
    const composite = new THREE.NodeMaterial();
    const depthTex = this.depthA.texture, sceneTex = this.sceneRT.texture, thickTex = this.thick.texture;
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
      const n = select(n0.z.lessThan(0), n0.negate(), n0);          // face the camera, whatever the screen y axis
      const V = normalize(P.negate());
      const NdotV = max(dot(n, V), 0);
      const th = texture(thickTex, vUv);
      const thickness = th.x.mul(u.thickScale);
      const foam = th.y.div(max(th.x, 1e-4));
      const refracted = texture(sceneTex, vUv.add(n.xy.mul(min(thickness, 0.3).mul(0.12).add(0.006)))).rgb;
      const sigma = vec3(95, 38, 9);                               // per metre (tinted past real water so a 10 cm slab reads): red goes first -> blue-green depths
      const transmit = exp(sigma.mul(thickness).negate());
      const scatter = vec3(0.02, 0.1, 0.3);
      const body = refracted.mul(transmit).add(scatter.mul(float(1).sub(transmit)));
      const R = reflect(V.negate(), n);
      const Rworld = u.cameraWorld.mul(vec4(R, 0)).xyz;
      const env = pmremTexture(envTexture, Rworld, float(0.03)).rgb.mul(0.85);
      const fresnel = float(0.02).add(float(0.98).mul(pow(float(1).sub(NdotV), 5)));
      const H = normalize(u.sunDir.add(V));
      const specular = pow(max(dot(n, H), 0), 420).mul(9.0);
      const water = mix(body, env, fresnel).add(specular);
      const foamAmount = smoothstep(0.12, 0.55, foam).mul(0.9);
      const foamLit = vec3(0.93, 0.96, 1.0).mul(dot(n, u.sunDir).mul(0.3).add(0.8));
      const liquid = mix(water, foamLit, foamAmount);
      const coverage = smoothstep(0.0, 0.006, thickness);
      const color = mix(background.rgb, liquid, coverage);
      return vec4(select(c.w.greaterThan(0.5), color, background.rgb), 1);
    })();
    this.composite = new THREE.QuadMesh(composite);
  }

  resize() {
    renderer.getDrawingBufferSize(this.size);
    const w = Math.max(1, this.size.x), h = Math.max(1, this.size.y);
    if (this.sceneRT.width === w && this.sceneRT.height === h) return;
    this.sceneRT.setSize(w, h);
    this.depthA.setSize(w, h);
    this.depthB.setSize(w, h);
    this.thick.setSize(Math.ceil(w / 2), Math.ceil(h / 2));
    this.u.texel.value.set(1 / w, 1 / h);
  }

  render(radius, thickScale) {
    this.resize();
    const u = this.u;
    u.projScale.value = this.size.y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    u.radius.value = radius;
    u.thickScale.value = thickScale;
    u.cameraWorld.value.copy(camera.matrixWorld);
    u.sunDir.value.copy(sun.position).normalize().transformDirection(camera.matrixWorldInverse);
    renderer.setRenderTarget(this.sceneRT);
    renderer.render(scene, camera);
    const clear = renderer.getClearColor(new THREE.Color()), clearAlpha = renderer.getClearAlpha();
    renderer.setClearColor(0x000000, 0);
    fluidScene.overrideMaterial = this.depthMaterial;
    renderer.setRenderTarget(this.depthA);
    renderer.render(fluidScene, camera);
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
try {
  liquid = new Liquid();
} catch (error) {
  console.error('[viewer3d] liquid view unavailable, using particles', error);
}

// ------------------------------------------------------------------ implicit liquid surface (GPU point-density field)
// Per tank and per frame, all on the GPU: every particle (spray too, at a reduced weight with hysteresis) is splatted
// as a poly6 kernel into a density grid (walls and floor mirrored by splatting mirror images), Gaussian-blurred and
// smoothed in time; a jump flood gives the distance to the iso line, Newton-refined near it so the surface is the
// smooth density contour itself. A second jump flood carries the largest inscribed disc over each body (its medial
// thickness): deep water spans the slab with a meniscus at each pane, a ligament is a rod and a droplet a ball. A box
// over the tank interior sphere-traces that field through one cubic B-spline lookup (march, normals, inside path).
const FIELD = {
  kernel: Number(params.get('kh')) || 2.4,     // splat radius, particle spacings
  blur: Number(params.get('blur')) || 2.0,     // Gaussian sigma of the density, particle spacings (a smooth sheet)
  iso: Number(params.get('iso')) || 0.3,       // 1 = a packed lattice; a one-particle sheet peaks near 0.42
  tau: Number(params.get('tau') ?? 0.03),      // s, time constant of the density's temporal smoothing
  sprayWeight: 0.7,                            // density weight of a spray particle ...
  sprayHold: 0.1, sprayFade: 0.1,              // ... held 100 ms after the server's spray flag clears, faded 100 ms
  foamDecay: 1.5,                              // s, per-particle foam decay
  thickBlur: 0.02,                             // m, sigma of the smoothing over the medial thickness
};
const FIELD_CELL = 0.5;                                       // cell size, in particle spacings ...
const FIELD_MAX_CELLS = Number(params.get('cells')) || 448;   // ... capped across the tank width
const JFA_STEPS = [16, 8, 4, 2, 1];   // distance jump flood: reach 31 cells; an odd count ends in S1
// half-resolution sweep: thickness jump flood (reach 63 half cells) with a column min-scan (127 half cells); ends in M1
const SWEEP_STEPS = [[32, 1], [16, 2], [8, 4], [4, 8], [2, 16], [1, 32], [1, 64]];
const THICK_RIM = 0.6;               // a disc also covers this share of its radius around itself (at most 3 cm)
const MAX_SOLIDS = 8;                // scenario solids clipping the field
const HALF_DEPTH = SLAB_DEPTH / 2;
const PANEL_Z = -(SLAB_DEPTH / 2 + GLASS / 2);                // inner face of the ruled back panel
const RULER_PX = 1600;                                        // ruler canvas width (rulerTexture)

// Shader vars with constant initialisers: three r180 resolves a node's type by walking its whole input graph (no
// cache, and a var walks into its initialiser), which explodes on a ray marcher's shared subexpressions. A var that
// starts as a constant and is then assigned keeps every type lookup O(1).
const F = (e) => { const x = float(0).toVar(); x.assign(e); return x; };
const V2 = (e) => { const x = vec2(0).toVar(); x.assign(e); return x; };
const V3 = (e) => { const x = vec3(0).toVar(); x.assign(e); return x; };
const V4 = (e) => { const x = vec4(0).toVar(); x.assign(e); return x; };

// One program per surface material: structurally equal node materials would otherwise share the first one's uniforms.
let nodeSerial = 0;

function gaussWeights(sigma) {   // taps at k cells, k = -R..R, normalised
  const R = Math.max(1, Math.ceil(3 * sigma));
  const w = [];
  for (let k = -R; k <= R; k++) w.push(Math.exp(-(k ** 2) / (2 * sigma * sigma)));
  const sum = w.reduce((a, b) => a + b, 0);
  return { R, w: w.map((v) => v / sum) };
}

// The field runs as raw WebGPU passes on three's device: pipelines and bind groups are built once per grid size and
// cached, and a frame is one instance upload, one command encoder (a splat pass, 17 full-screen passes and a copy)
// and one submit, so its CPU cost stays a fraction of a millisecond. Only the two textures the surface shaders sample
// (.texture, .materialTexture) are three textures; three owns them and the field renders into their GPU textures.
// API kept from the CPU field (scenarios_client.js builds extra liquids with it and wraps request/finish):
// resize(W, s), request(xs, ys, fs, m, s[, ws[, mats]]) builds this frame's field into .texture, finish() runs after
// each build. setSolids(obstacles) clips the liquid by a scenario's solids (header "obstacles", tank metres).
// .texture is (signed distance, foam, medial thickness, depth below the surface); .materialTexture is the blurred
// density (w, w foam, w oil, w honey), the liquid's material fractions.
const FIELD_WGSL = /* wgsl */ `
struct Params {
  size: vec2f, c: f32, iso: f32,          // field extent (m), cell (m), iso density
  keep: f32, h: f32, norm: f32, wet: f32, // EMA share kept, splat radius (m), poly6 normaliser, solid wetting (m)
  reach: f32, rim: f32, belowCap: f32, pad0: f32,
  grid: vec4i,                            // nx, ny, half-resolution hx, hy
  solids: array<vec4f, ${2 * MAX_SOLIDS}>, // per solid (kind 1 box | 2 capsule | 0 none, a, b, c), (d, e, 0, 0)
};
struct Step { step: i32, scan: i32, pad0: i32, pad1: i32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var t0: texture_2d<f32>;
@group(0) @binding(3) var t1: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(q * 2.0 - 1.0, 0.0, 1.0);
}
// texel (i, j) is the cell centred at ((i, j) + 0.5) * cell: row 0 is the tank floor
fn ld(t: texture_2d<f32>, q: vec2i) -> vec4f {
  return textureLoad(t, clamp(q, vec2i(0), vec2i(textureDimensions(t)) - 1), 0);
}
fn cellAt(q: vec2i, scale: f32) -> vec2f { return (vec2f(q) + 0.5) * P.c * scale; }
fn grad(t: texture_2d<f32>, q: vec2i) -> vec2f {   // density gradient per metre
  return vec2f(ld(t, q + vec2i(1, 0)).x - ld(t, q - vec2i(1, 0)).x, ld(t, q + vec2i(0, 1)).x - ld(t, q - vec2i(0, 1)).x)
    / (2.0 * P.c);
}
fn solidDistance(p: vec2f) -> f32 {   // 2D distance to the nearest solid (m)
  var best = 1e3;
  for (var i = 0; i < ${MAX_SOLIDS}; i++) {
    let a = P.solids[2 * i];
    let b = P.solids[2 * i + 1];
    if (a.x < 0.5) { continue; }
    let rel = p - a.yz;
    var d: f32;
    if (a.x < 1.5) {
      let cs = cos(b.y);
      let sn = sin(b.y);
      let qd = abs(vec2f(cs * rel.x + sn * rel.y, cs * rel.y - sn * rel.x)) - vec2f(a.w, b.x);
      d = length(max(qd, vec2f(0.0))) + min(max(qd.x, qd.y), 0.0);
    } else {
      let ba = vec2f(a.w, b.x) - a.yz;
      let t = clamp(dot(rel, ba) / max(dot(ba, ba), 1e-9), 0.0, 1.0);
      d = length(rel - ba * t) - b.y;
    }
    best = min(best, d);
  }
  return best;
}

@fragment fn blurH(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 splats
  var w = array<f32, BLUR_N>(BLUR_W);
  var acc = vec4f(0.0);
  for (var k = 0; k < BLUR_N; k++) { acc += ld(t0, vec2i(pos.xy) + vec2i(k - BLUR_R, 0)) * w[k]; }
  return acc;
}
@fragment fn blurV(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 blurH, t1 last frame's density
  var w = array<f32, BLUR_N>(BLUR_W);
  var acc = vec4f(0.0);
  for (var k = 0; k < BLUR_N; k++) { acc += ld(t0, vec2i(pos.xy) + vec2i(0, k - BLUR_R)) * w[k]; }
  return mix(acc, ld(t1, vec2i(pos.xy)), P.keep);
}
// seeds: the iso crossing in each boundary cell, placed on the smooth contour by one Newton step
@fragment fn seed(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 density
  let q = vec2i(pos.xy);
  let r0 = ld(t0, q).x;
  let inside = select(0.0, 1.0, r0 > P.iso);
  var diff = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = select(vec2i(0, 2 * (k - 2) - 1), vec2i(2 * k - 1, 0), k < 2);
    diff += abs(select(0.0, 1.0, ld(t0, q + o).x > P.iso) - inside);
  }
  let g = grad(t0, q);
  var st = g * (P.iso - r0) / max(dot(g, g), 1e-4);
  st *= min(1.0, P.c / max(length(st), 1e-9));
  return select(vec4f(-1e4, -1e4, 0.0, 0.0), vec4f(cellAt(q, 1.0) + st, 0.0, 0.0), diff > 0.5);
}
@fragment fn jfa(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 seeds: nearest seed
  let q = vec2i(pos.xy);
  let here = cellAt(q, 1.0);
  var best = ld(t0, q);
  var bd = length(best.xy - here);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let cand = ld(t0, q + vec2i(dx, dy) * S.step);
      let d = length(cand.xy - here);
      if (d < bd) { best = cand; bd = d; }
    }
  }
  return best;
}
// signed distance: Newton estimate from the smooth density near the contour, the jump flood further out (a lower
// bound past its reach). Liquid within P.wet of a solid meets it; solids clip it.
@fragment fn dist(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 density, t1 nearest seeds
  let q = vec2i(pos.xy);
  let p = cellAt(q, 1.0);
  let s = ld(t0, q);
  let g = grad(t0, q);
  let dj = min(length(ld(t1, q).xy - p), P.reach);
  let sgn = select(1.0, -1.0, s.x > P.iso);
  let dn = clamp((P.iso - s.x) / max(length(g), 2.0), -3.0 * P.c, 3.0 * P.c);
  var d = mix(dn, sgn * dj, smoothstep(1.5 * P.c, 3.0 * P.c, dj));
  let ds = solidDistance(p);
  d = max(d - max(P.wet - ds, 0.0), -ds);
  return vec4f(d, clamp(s.y / max(s.x, 0.02), 0.0, 1.0), max(-d, 0.0), s.x);
}
// Half resolution, two scans in one set of passes. (1) Medial thickness: the largest inscribed disc covering each
// cell (centre, radius), spread by a jump flood; a disc also covers a rim around itself, so crests on a deep body stay
// full-depth and only bodies thin as a whole round off through the slab. (2) Depth below the surface straight above
// (daylight comes from above): a doubling min-scan up each column for the first air cell; air pockets narrower than
// about 3 cells don't count.
@fragment fn minit(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 distance (full resolution)
  let hq = vec2i(pos.xy);
  var z = 0.0;
  var air = true;
  for (var k = 0; k < 4; k++) {
    let v = ld(t0, hq * 2 + vec2i(k & 1, k >> 1));
    z = max(z, v.z);
    air = air && v.x > 1.5 * P.c;
  }
  let p = cellAt(hq, 2.0);
  return vec4f(p, z, select(1e4, p.y, air));
}
@fragment fn sweep(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 discs and column scan
  let hq = vec2i(pos.xy);
  let here = cellAt(hq, 2.0);
  let own = ld(t0, hq);
  var best = own;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let cand = ld(t0, hq + vec2i(dx, dy) * S.step);
      let covers = length(cand.xy - here) < cand.z + min(cand.z * P.rim, 0.03) + 3.0 * P.c;
      if (cand.z > best.z && covers) { best = cand; }
    }
  }
  return vec4f(best.xyz, min(own.w, ld(t0, hq + vec2i(0, S.scan)).w));
}
@fragment fn compose(@builtin(position) pos: vec4f) -> @location(0) vec4f {   // t0 distance, t1 discs (half)
  let q = vec2i(pos.xy);
  let p = ld(t0, q);
  let y = cellAt(q, 1.0).y;
  // an air pocket enclosed by liquid within HOLE_R cells (all eight ways) is filled: the sim is 2D, so a pocket would
  // otherwise be a tube through the slab
  var d = p.x;
  if (d > 0.0) {
    var enclosed = true;
    for (var k = 0; k < 9; k++) {
      let o = vec2i(k % 3 - 1, k / 3 - 1);
      if (k != 4) { enclosed = enclosed && ld(t0, q + o * HOLE_R).x < 0.0; }
    }
    if (enclosed) { d = -P.c; }
  }
  let hq = q / 2;
  var tw = array<f32, THICK_N>(THICK_W);
  var t = vec2f(0.0);
  for (var k = 0; k < THICK_N; k++) {
    let z = ld(t1, hq + vec2i(k % THICK_D - THICK_R, k / THICK_D - THICK_R)).z;
    t += vec2f(z, select(0.0, 1.0, z > 0.0)) * tw[k];
  }
  var bw = array<f32, BELOW_N>(BELOW_W);   // across columns: no vertical streaks
  var below = 0.0;
  for (var k = 0; k < BELOW_N; k++) { below += clamp(ld(t1, hq + vec2i(k - BELOW_R, 0)).w - y, 0.0, P.belowCap) * bw[k]; }
  return vec4f(d, p.y, select(0.0, t.x / t.y, t.y > 1e-3), select(0.0, below, d < 0.0));
}
`;
const SPLAT_WGSL = /* wgsl */ `
struct Params { size: vec2f, c: f32, iso: f32, keep: f32, h: f32, norm: f32, wet: f32, pad: vec4f, grid: vec4i };
@group(0) @binding(0) var<uniform> P: Params;
struct Splat { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) d: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) s: vec4f) -> Splat {   // s: x, y (m), weight, 2 material + foam
  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let w = s.xy + corner * P.h;
  let extent = vec2f(P.grid.xy) * P.c;
  var o: Splat;
  o.pos = vec4f(w.x / extent.x * 2.0 - 1.0, 1.0 - w.y / extent.y * 2.0, 0.0, 1.0);   // y = 0 on row 0
  o.q = corner;
  o.d = s.zw;
  return o;
}
@fragment fn fs(i: Splat) -> @location(0) vec4f {   // poly6 kernel; channels: density, foam, oil, honey
  let k = max(1.0 - dot(i.q, i.q), 0.0);
  let w = k * k * k * P.norm * i.d.x;
  let id = floor(i.d.y * 0.5);
  return w * vec4f(1.0, i.d.y - 2.0 * id, select(0.0, 1.0, id == 1.0), select(0.0, 1.0, id == 2.0));
}
`;
const FIELD_PARAMS_FLOATS = 16 + 8 * MAX_SOLIDS;

class SurfaceField {
  constructor() {
    this.nx = 0; this.ny = 0; this.width = 0; this.spacing = 0; this.cell = 1;
    this.texture = null; this.materialTexture = null; this.gpu = null; this.frame = null;
    this.ms = 0; this.fresh = true; this.capacity = 0; this.last = 0; this.solidsKey = '';
    this.params = new Float32Array(FIELD_PARAMS_FLOATS);
    this.gridInts = new Int32Array(this.params.buffer, 48, 4);
  }

  get device() { return renderer.backend.device; }

  ensureCapacity(m) {
    if (this.capacity >= m) return;
    this.instances?.destroy();
    this.capacity = Math.max(8192, Math.ceil(m * 1.25));
    this.data = new Float32Array(4 * this.capacity);
    this.instances = this.device.createBuffer({ size: this.data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  }

  setSolids(obstacles) {   // [{kind, p: [a, b, c, d, e]}] in tank metres; MAX_SOLIDS at most
    const key = obstacles.length ? JSON.stringify(obstacles) : '';
    if (key === this.solidsKey) return;
    this.solidsKey = key;
    const v = this.params;
    v.fill(0, 16);
    obstacles.slice(0, MAX_SOLIDS).forEach((o, i) => {
      const [a, b, c, d, e] = o.p;
      v.set([o.kind === 'box' ? 1 : 2, a, b, c, d, e, 0, 0], 16 + 8 * i);
    });
  }

  resize(W, s) {
    const nx = Math.min(FIELD_MAX_CELLS, Math.max(48, Math.round(W / (FIELD_CELL * s))));
    if (nx === this.nx && W === this.width && s === this.spacing) return;
    this.dispose();
    const c = W / nx, ny = Math.ceil(TANK_HEIGHT / c) + 2, hx = Math.ceil(nx / 2), hy = Math.ceil(ny / 2);
    const h = FIELD.kernel * s;
    Object.assign(this, { nx, ny, width: W, spacing: s, cell: c });
    this.params.set([W, ny * c, c, FIELD.iso, 0, h, 4 * s * s / (Math.PI * h * h), s, 31 * c, THICK_RIM, 254 * c, 0]);
    this.gridInts.set([nx, ny, hx, hy]);
    this.build();
    this.fresh = true;
  }

  dispose() {
    if (!this.gpu) return;
    this.gpu.textures.forEach((t) => t.destroy());
    this.gpu.buffers.forEach((b) => b.destroy());
    this.texture.dispose(); this.materialTexture.dispose();
    this.gpu = null;
  }

  build() {
    const device = this.device, { nx, ny, cell: c } = this, hx = Math.ceil(nx / 2), hy = Math.ceil(ny / 2);
    const shared = (FIELD_SHARED.device === device ? FIELD_SHARED : initFieldShared(device));
    const textures = [], buffers = [];
    const raw = (w, h, format) => {
      const t = device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
      textures.push(t);
      return t;
    };
    const sampled = (w, h) => {   // a three texture (the surface shaders sample it, linearly filtered)
      const t = new THREE.StorageTexture(w, h);
      Object.assign(t, { type: THREE.HalfFloatType, generateMipmaps: false });
      renderer.initTexture(t);
      return t;
    };
    this.texture = sampled(nx, ny);
    this.materialTexture = sampled(nx, ny);
    const gpuOf = (t) => renderer.backend.get(t).texture;
    const T = {
      A: raw(nx, ny, 'rgba16float'), B: raw(nx, ny, 'rgba16float'), C: raw(nx, ny, 'rgba16float'),
      S0: raw(nx, ny, 'rgba32float'), S1: raw(nx, ny, 'rgba32float'), P: raw(nx, ny, 'rgba32float'),
      M0: raw(hx, hy, 'rgba32float'), M1: raw(hx, hy, 'rgba32float'),
      H: gpuOf(this.materialTexture), out: gpuOf(this.texture),
    };
    const paramBuffer = device.createBuffer({ size: this.params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(paramBuffer);
    // shader constants baked per grid: blur weights (cells), thickness smoothing (half cells), depth smoothing
    const list = (w) => w.map((v) => v.toFixed(7)).join(', ');
    const blur = gaussWeights(FIELD.blur * this.spacing / c);
    const tSigma = Math.max(0.6, FIELD.thickBlur / (2 * c)), tR = Math.min(3, Math.ceil(2 * tSigma)), tD = 2 * tR + 1;
    const tw = [];
    for (let k = 0; k < tD * tD; k++) tw.push(Math.exp(-(((k % tD) - tR) ** 2 + (Math.floor(k / tD) - tR) ** 2) / (2 * tSigma * tSigma)));
    const below = gaussWeights(Math.max(0.8, 0.01 / c));
    const code = FIELD_WGSL
      .replaceAll('BLUR_N', `${blur.w.length}`).replaceAll('BLUR_R', `${blur.R}`).replaceAll('BLUR_W', list(blur.w))
      .replaceAll('THICK_N', `${tw.length}`).replaceAll('THICK_D', `${tD}`).replaceAll('THICK_R', `${tR}`)
      .replaceAll('THICK_W', list(tw))
      .replaceAll('HOLE_R', `${Math.max(2, Math.round(0.016 / c))}`)
      .replaceAll('BELOW_N', `${below.w.length}`).replaceAll('BELOW_R', `${below.R}`).replaceAll('BELOW_W', list(below.w));
    const module = device.createShaderModule({ code, label: 'nefo field' });
    const pipelines = {};
    const pipeline = (entry, format) => (pipelines[entry + format] ??= device.createRenderPipeline({
      label: `nefo field ${entry}`, layout: shared.layout,
      vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: entry, targets: [{ format }] },
    }));
    const views = new Map();
    const view = (t) => { if (!views.has(t)) views.set(t, t.createView()); return views.get(t); };
    const bind = (step, a, b) => device.createBindGroup({ layout: shared.layout.bindGroupLayout, entries: [
      { binding: 0, resource: { buffer: paramBuffer } }, { binding: 1, resource: { buffer: step } },
      { binding: 2, resource: view(a ?? shared.dummy) }, { binding: 3, resource: view(b ?? shared.dummy) },
    ] });
    const passes = [];
    const add = (entry, target, a, b, step = shared.steps[0]) => passes.push({
      pipeline: pipeline(entry, target.format), group: bind(step, a, b), view: view(target),
    });
    add('blurH', T.B, T.A);
    add('blurV', T.C, T.B, T.H);
    add('seed', T.S0, T.C);
    JFA_STEPS.forEach((step, i) => add('jfa', i % 2 ? T.S0 : T.S1, i % 2 ? T.S1 : T.S0, null, shared.steps[i]));
    add('dist', T.P, T.C, T.S1);
    add('minit', T.M0, T.P);
    SWEEP_STEPS.forEach((_, i) => add('sweep', i % 2 ? T.M0 : T.M1, i % 2 ? T.M1 : T.M0, null, shared.steps[JFA_STEPS.length + i]));
    add('compose', T.out, T.P, T.M1);
    const splatGroup = device.createBindGroup({ layout: shared.splatPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: paramBuffer } }] });
    this.gpu = { textures, buffers, paramBuffer, passes, splatGroup, shared, splatView: view(T.A), C: T.C, H: T.H, size: [nx, ny] };
  }

  // ws: per-particle density weight (default 1); mats: per-particle material (0 water, 1 oil, 2 honey; default 0)
  request(xs, ys, fs, m, s, ws = null, mats = null) {
    const t0 = performance.now(), dt = Math.min(0.1, Math.max(0.001, (t0 - this.last) / 1000));
    this.last = t0;
    this.ensureCapacity(4 * m);
    const data = this.data, W = this.width, h = this.params[5];
    let k = 0;
    for (let i = 0; i < m; i++) {   // walls and floor are mirrors: particles within a kernel of one splat twice
      const x = xs[i], y = ys[i], w = ws ? ws[i] : 1, tag = 2 * (mats ? mats[i] : 0) + Math.min(fs[i], 0.999);
      const left = x < h, right = x > W - h, low = y < h;
      data[k++] = x; data[k++] = y; data[k++] = w; data[k++] = tag;
      if (left) { data[k++] = -x; data[k++] = y; data[k++] = w; data[k++] = tag; }
      if (right) { data[k++] = 2 * W - x; data[k++] = y; data[k++] = w; data[k++] = tag; }
      if (low) {
        data[k++] = x; data[k++] = -y; data[k++] = w; data[k++] = tag;
        if (left) { data[k++] = -x; data[k++] = -y; data[k++] = w; data[k++] = tag; }
        if (right) { data[k++] = 2 * W - x; data[k++] = -y; data[k++] = w; data[k++] = tag; }
      }
    }
    this.params[4] = this.fresh ? 0 : Math.exp(-dt / FIELD.tau);
    this.fresh = false;
    const device = this.device, g = this.gpu;
    if (k) device.queue.writeBuffer(this.instances, 0, data, 0, k);
    device.queue.writeBuffer(g.paramBuffer, 0, this.params);
    const encoder = device.createCommandEncoder({ label: 'nefo field' });
    const clear = { loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] };
    const splat = encoder.beginRenderPass({ colorAttachments: [{ view: g.splatView, ...clear }] });
    if (k) {
      splat.setPipeline(g.shared.splatPipeline);
      splat.setBindGroup(0, g.splatGroup);
      splat.setVertexBuffer(0, this.instances);
      splat.draw(4, k / 4);
    }
    splat.end();
    g.passes.forEach((p, i) => {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: p.view, ...clear }] });
      pass.setPipeline(p.pipeline);
      pass.setBindGroup(0, p.group);
      pass.draw(3);
      pass.end();
      if (i === 1) encoder.copyTextureToTexture({ texture: g.C }, { texture: g.H }, g.size);   // blurred density
    });
    device.queue.submit([encoder.finish()]);
    this.ms = performance.now() - t0;
    this.finish();
  }

  finish() {}   // hook: called after every build
}

// device-wide pieces shared by every field: the bind group layout, the splat pipeline, the per-pass step constants
const FIELD_SHARED = { device: null };
function initFieldShared(device) {
  const texture = { sampleType: 'unfilterable-float' }, F = GPUShaderStage.FRAGMENT;
  const bindGroupLayout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: F, buffer: {} }, { binding: 1, visibility: F, buffer: {} },
    { binding: 2, visibility: F, texture }, { binding: 3, visibility: F, texture },
  ] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  layout.bindGroupLayout = bindGroupLayout;
  const module = device.createShaderModule({ code: SPLAT_WGSL, label: 'nefo splat' });
  const add = { operation: 'add', srcFactor: 'one', dstFactor: 'one' };
  const splatPipeline = device.createRenderPipeline({
    label: 'nefo splat', layout: 'auto',
    vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }] },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba16float', blend: { color: add, alpha: add } }] },
    primitive: { topology: 'triangle-strip' },
  });
  const steps = [...JFA_STEPS.map((k) => [k, 0]), ...SWEEP_STEPS].map(([step, scan]) => {
    const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, new Int32Array([step, scan, 0, 0]));
    return buffer;
  });
  const dummy = device.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  return Object.assign(FIELD_SHARED, { device, layout, splatPipeline, steps, dummy });
}

function softboxEnvironment() {   // a grey studio with long softboxes: long highlights on the glass and the water
  const env = new THREE.Scene();
  const room = new THREE.Mesh(new THREE.BoxGeometry(14, 7, 14),
    new THREE.MeshBasicMaterial({ color: 0x8c949a, side: THREE.BackSide }));
  room.position.y = 2.5;
  env.add(room);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(14, 14), new THREE.MeshBasicMaterial({ color: 0x5d656b }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.99;
  env.add(ground);
  const box = (w, h, intensity, position, look) => {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(1, 0.98, 0.95).multiplyScalar(intensity), side: THREE.DoubleSide }));
    mesh.position.set(...position);
    mesh.lookAt(...look);
    env.add(mesh);
  };
  box(7, 0.9, 9, [0, 5.5, 0.6], [0, 0, 0.6]);       // overhead strip along the tanks
  box(5, 1.4, 6, [0, 3.2, -5.5], [0, 0.4, 0]);      // behind and above: the rim on the surface
  box(1.8, 3.2, 5, [-4.5, 2.6, 3.5], [0, 0.4, 0]);  // key, front left
  box(1.2, 2.6, 2.5, [5, 2.2, 2.5], [0, 0.4, 0]);   // fill, front right
  return env;
}

const surfaceShared = {
  sunDir: uniform(new THREE.Vector3(0, 1, 0)),   // world, towards the sun
  pixelAngle: uniform(0.001),                    // metres per pixel at 1 m
  panelLight: uniform(Number(params.get('panel')) || 1.0),    // lit brightness of the back panel
  envScale: uniform(0.9),
};
// Water colour. Clear water tinted teal along the line of sight; the light that reaches a point has come down through
// the water above it, so the in-scattered colour deepens from glassy teal under the surface to blue-green at depth
// (art targets about #6fb3c6 just under, #2e6f8c at 0.5 m, #1d4f6a at the floor).
const vecParam = (name, fallback) => vec3(...(params.get(name) ?? fallback).split(',').map(Number));
const SIGMA = vecParam('sigma', '20,6.5,4');           // absorption along the line of sight (1/m)
const LIGHT_SIGMA = vecParam('lsigma', '4.5,3.0,2.2');  // daylight lost per metre below the surface
const SCATTER = vecParam('scatter', '0.06,0.26,0.36');  // in-scattered daylight just under the surface (linear)
const WATER_LOOK = [SIGMA, LIGHT_SIGMA, SCATTER];   // scenarios: other liquids pass their own look
// Other liquids of a scenario, tinted by their fraction in the field: oil absorbs blue (thin layers gold, deep ones
// amber); honey is darker and browner.
const MATERIAL_IDS = { water: 0, oil: 1, honey: 2 };
const OIL_LOOK = [vec3(1.4, 3.4, 16), vec3(0.9, 2.4, 10), vec3(0.2, 0.13, 0.02)];
const HONEY_LOOK = [vec3(5, 13, 45), vec3(3, 8, 26), vec3(0.15, 0.07, 0.006)];
const TANK_BASE = vec3(0.11, 0.125, 0.14);              // the lit metal base seen through the floor glass
const FOAM_ALBEDO = vec3(0.905, 0.94, 0.965);           // #f4f8fb
const WATERLINE = vec3(0.91, 0.96, 1.0);                // #f5fbff
const caustic = (x, y, depthBelow) => {   // bright moving web under a rippled surface (sum of waves, zero crossings)
  const a = sin(x.mul(131).add(y.mul(47)).add(time.mul(1.7)));
  const b = sin(x.mul(-97).add(y.mul(71)).add(time.mul(1.3)).add(1.7));
  const c = sin(x.mul(59).sub(y.mul(113)).sub(time.mul(2.1)).add(0.6));
  const d = sin(x.mul(173).add(y.mul(-29)).add(time.mul(2.6)).add(4.1));
  const web = pow(max(float(1).sub(abs(a.add(b).add(c).add(d)).mul(0.5)), 0), 10);
  return float(1).add(web.mul(0.3).mul(smoothstep(0.0, 0.02, depthBelow)).mul(exp(depthBelow.mul(-5))));
};

// materialTex (optional): the field's blurred density (w, w foam, w oil, w honey); tints by the material fractions
function makeSurfaceMaterial(fieldTex, rulerTex, look = null, materialTex = null) {
  // scenarios: a look {sigma, lightSigma, scatter, depthBias} (oil, honey) replaces the water colours
  const [SIGMA0, LIGHT_SIGMA0, SCATTER0] = look ? [look.sigma, look.lightSigma, look.scatter] : WATER_LOOK;
  const S = surfaceShared, H = HALF_DEPTH;
  const u = {
    origin: uniform(new THREE.Vector3()),        // world position of the interior's (x = 0, y = 0, z = 0)
    size: uniform(new THREE.Vector2(1, TANK_HEIGHT)),
    grid: uniform(new THREE.Vector2(1, 1)),      // field cells (nx, ny); square cells, so the field spans size.x by
    eps: uniform(0.001),                         // ny / nx * size.x (normal sampling offset, m)
    rest: uniform(-1),                           // rest level (m); the dashed line itself is on the front glass now
    tube: uniform(new THREE.Vector4()),          // a clear pipe: axis from (x, y) to (z, w), tank metres ...
    tubeR: uniform(0),                           // ... and inner radius (0: none); the liquid in it is round
  };
  const domain = vec2(u.size.x, u.grid.y.mul(u.size.x).div(u.grid.x));
  const fieldS = (p) => {   // cubic B-spline of all four channels from four bilinear taps: one smooth field (C2)
    const tc = V2(p.xy.div(domain).mul(u.grid).sub(0.5));
    const f = V2(fract(tc)), i = V2(floorNode(tc));
    const f2 = V2(f.mul(f)), f3 = V2(f2.mul(f)), omf = V2(vec2(1).sub(f));
    const w0 = V2(omf.mul(omf).mul(omf).div(6));
    const w1 = V2(f3.mul(3).sub(f2.mul(6)).add(4).div(6));
    const w2 = V2(f3.mul(-3).add(f2.mul(3)).add(f.mul(3)).add(1).div(6));
    const w3 = V2(f3.div(6));
    const g0 = V2(w0.add(w1)), g1 = V2(w2.add(w3));
    const h0 = V2(i.sub(0.5).add(w1.div(g0)).div(u.grid)), h1 = V2(i.add(1.5).add(w3.div(g1)).div(u.grid));
    const tap = (x, y) => texture(fieldTex, vec2(x, y)).level(0);
    return V4(g0.y.mul(g0.x.mul(tap(h0.x, h0.y)).add(g1.x.mul(tap(h1.x, h0.y))))
      .add(g1.y.mul(g0.x.mul(tap(h0.x, h1.y)).add(g1.x.mul(tap(h1.x, h1.y))))));
  };
  // half-depth through the slab from the medial thickness T: H tanh(x + x^2), x = T / H. A droplet of radius a is a
  // ball (half-depth ~ a), a ligament a rod, water 4 cm thick or more spans the slab
  const halfZOf = (T) => {
    const x = F(T.div(H)), e2 = F(exp(x.add(x.mul(x)).mul(-2)));
    return F(float(H).mul(float(1).sub(e2)).div(float(1).add(e2)));
  };
  const tubeAt = (p) => {   // inside a clear pipe's span: the cylinder's distance and the half-depth it allows at p
    const a = V2(u.tube.xy), ba = V2(u.tube.zw.sub(a)), pa = V2(p.xy.sub(a));
    const t = F(dot(pa, ba).div(max(dot(ba, ba), 1e-9)));
    const rho = F(length(pa.sub(ba.mul(clamp(t, 0, 1)))));
    const on = u.tubeR.greaterThan(0).and(t.greaterThan(0)).and(t.lessThan(1));
    return {
      sd: F(select(on, length(vec2(rho, p.z)).sub(u.tubeR), float(-1e3))),
      half: F(select(on, sqrt(max(u.tubeR.mul(u.tubeR).sub(rho.mul(rho)), 0)), float(1e3))),
    };
  };
  // 2D field -> 3D body, clipped by the walls and floor. The profile is continuous: a round cross-section (radius =
  // half-depth) for any body short of the slab depth, square for full-depth water, where the surface climbs each pane
  // (concave meniscus).
  const shape = (s, p) => {
    const halfZ = halfZOf(s.z);
    const r = F(halfZ.mul(float(1).sub(smoothstep(0.9 * H, 0.995 * H, halfZ))).add(0.0003));   // round unless it fills the slab
    const full = F(smoothstep(0.85 * H, H, halfZ));
    const dm = F(s.x.sub(full.mul(0.0025).mul(exp(float(H).sub(abs(p.z)).div(-0.0027)))));
    const qx = F(dm.add(r)), qy = F(abs(p.z).sub(halfZ.sub(r)));
    const slab = F(length(max(vec2(qx, qy), 0)).add(min(max(qx, qy), 0)).sub(r));
    const walls = F(max(max(p.x.negate(), p.x.sub(u.size.x)), p.y.negate()));
    return { sd: F(max(max(slab, walls), tubeAt(p).sd)), dm, halfZ, full };
  };
  const sdf = (p) => shape(fieldS(p), p).sd;
  const normalAt = (p) => {   // tetrahedral gradient of the same smooth field
    const ks = [vec3(1, -1, -1), vec3(-1, -1, 1), vec3(-1, 1, -1), vec3(1, 1, 1)];
    const g = V3(vec3(0));
    for (const k of ks) {
      const q = V3(p.add(k.mul(u.eps)));
      g.addAssign(k.mul(sdf(q)));
    }
    return V3(normalize(g));
  };
  // gentle capillary ripples on the free surface only (normals facing up): shading, not geometry
  const RIPPLES = [[90, 40, 13], [-60, 110, 15], [150, -70, 17], [-40, -170, 19]];   // kx, kz (rad/m), omega (rad/s)
  const rippled = (n0, p) => {
    const slope = V2(vec2(0));
    for (const [kx, kz, w] of RIPPLES) {
      const k = Math.hypot(kx, kz), c = cos(p.x.mul(kx).add(p.z.mul(kz)).add(time.mul(w))).mul(0.03 / k);
      slope.addAssign(vec2(c.mul(kx), c.mul(kz)));
    }
    const up = F(smoothstep(0.35, 0.85, n0.y));
    return V3(normalize(n0.add(vec3(slope.x.negate(), 0, slope.y.negate()).mul(up))));
  };
  const envAt = (dir, rough) => V3(pmremTexture(envTexture, dir, float(rough)).rgb.mul(S.envScale));
  const depthBelow = (p) => F(max(fieldS(p).w, 0));   // depth below the surface straight above (m)
  // what a ray leaving the water at e along dir sees: the ruled panel (lit through the water above it) or the room
  const beyond = (e, dir, travelled, LIGHT_SIGMA) => {
    const toPanel = F(max(e.z.sub(PANEL_Z).div(max(dir.z.negate(), 1e-3)), 0));
    const hit = V3(e.add(dir.mul(toPanel)));
    const puv = V2(vec2(hit.x.add(GLASS).div(u.size.x.add(2 * GLASS)), hit.y.add(GLASS).div(TANK_HEIGHT)));
    const onPanel = dir.z.lessThan(-0.02).and(puv.x.greaterThan(0)).and(puv.x.lessThan(1))
      .and(puv.y.greaterThan(0)).and(puv.y.lessThan(1));
    const footprint = F(travelled.add(toPanel).mul(S.pixelAngle));   // metres per pixel on the panel
    const texels = F(footprint.mul(RULER_PX).div(u.size.x.add(2 * GLASS)));
    const below = depthBelow(hit);
    const panel = V3(texture(rulerTex, puv).level(log2(max(texels, 1))).rgb.mul(S.panelLight)
      .mul(exp(LIGHT_SIGMA.mul(below).negate())).mul(caustic(hit.x, hit.y, below)));
    return { color: V3(select(onPanel, panel, envAt(dir, 0.08))), distance: toPanel };
  };

  const material = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide });
  const cacheKey = `nefo-surface-${++nodeSerial}`;
  material.customProgramCacheKey = () => cacheKey;
  material.fragmentNode = Fn(() => {
    const ro = V3(cameraPosition.sub(u.origin));
    const rd = V3(normalize(positionWorld.sub(cameraPosition)));
    // the interior box: march only between its entry and exit
    const inv = V3(vec3(1).div(rd));
    const ta = V3(vec3(0, 0, -H).sub(ro).mul(inv)), tb = V3(vec3(u.size.x, u.size.y, H).sub(ro).mul(inv));
    const tlo = V3(min(ta, tb)), thi = V3(max(ta, tb));
    const tFar = F(min(min(thi.x, thi.y), thi.z));
    const t = F(max(max(max(tlo.x, tlo.y), tlo.z), 0));
    const d = F(float(1));
    const p = V3(vec3(0));
    Loop(80, () => {
      p.assign(ro.add(rd.mul(t)));
      const sh = shape(fieldS(p), p);
      d.assign(sh.sd);
      If(d.lessThan(max(t.mul(S.pixelAngle).mul(0.4), 0.00015)).or(t.greaterThan(tFar)), () => { Break(); });
      // the 2D distance never overestimates; the 3D one is tighter for thin bodies (damped, refined below)
      t.addAssign(max(max(sh.dm, d.mul(0.7)), 0.00015));
    });
    If(t.greaterThan(tFar.add(0.0005)), () => { Discard(); });
    Loop(3, () => { t.addAssign(sdf(ro.add(rd.mul(t)))); });   // settle on the surface (either side)
    p.assign(ro.add(rd.mul(t)));
    If(sdf(p).greaterThan(0.002), () => { Discard(); });
    const s = V4(fieldS(p));
    const here = shape(s, p);
    // the liquid's colours, blended by the material fractions where the ray entered
    const SIGMA = V3(SIGMA0), LIGHT_SIGMA = V3(LIGHT_SIGMA0), SCATTER = V3(SCATTER0);
    if (materialTex) {
      const m = V4(texture(materialTex, p.xy.div(domain)).level(0));
      const oil = F(clamp(m.z.div(max(m.x, 1e-3)), 0, 1)), honey = F(clamp(m.w.div(max(m.x, 1e-3)), 0, 1));
      for (const [k, look] of [[oil, OIL_LOOK], [honey, HONEY_LOOK]]) {
        SIGMA.assign(mix(SIGMA, look[0], k)); LIGHT_SIGMA.assign(mix(LIGHT_SIGMA, look[1], k));
        SCATTER.assign(mix(SCATTER, look[2], k));
      }
    }
    const n = rippled(normalAt(p), p);
    const V = V3(rd.negate());
    const NdotV = F(max(dot(n, V), 0));
    const fresnel = F(float(0.02).add(float(0.98).mul(pow(float(1).sub(NdotV), 5))));
    const reflected = envAt(reflect(rd, n), 0.02);
    const NdotH = F(max(dot(n, normalize(S.sunDir.add(V))), 0));
    const specular = F(pow(NdotH, 2000).mul(30).add(pow(NdotH, 160).mul(0.5)));

    // inside: the slab's glass and the tank walls are planes (analytic exit); march only the free surface (2D field)
    const rr = V3(normalize(refract(rd, n, 1 / 1.33)));
    const q0 = V3(p.sub(n.mul(0.0006)));
    const big = float(9);
    const tz = F(select(abs(rr.z).greaterThan(1e-4), select(rr.z.greaterThan(0), float(H).sub(q0.z), float(-H).sub(q0.z)).div(rr.z), big));
    const ty = F(select(rr.y.lessThan(-1e-4), q0.y.negate().div(rr.y), big));
    const tx = F(select(abs(rr.x).greaterThan(1e-4), select(rr.x.greaterThan(0), u.size.x.sub(q0.x), q0.x.negate()).div(rr.x), big));
    const tMax = F(max(min(min(tz, ty), tx), 0));
    const xy = F(max(length(rr.xy), 0.05)), zr = F(max(abs(rr.z), 0.05));
    const ti = F(float(0)), tPrev = F(float(0)), through = F(float(0));
    const hzAt = (si, at) => F(min(halfZOf(si.z), tubeAt(at).half));
    const g = (at) => { const si = fieldS(at); return F(max(si.x, abs(at.z).sub(hzAt(si, at)))); };
    Loop(40, () => {
      const qi = V3(q0.add(rr.mul(ti)));
      const si = V4(fieldS(qi));
      const hz = hzAt(si, qi);
      If(max(si.x, abs(qi.z).sub(hz)).greaterThan(0), () => { through.assign(1); Break(); });
      If(ti.greaterThan(tMax.sub(1e-5)), () => { Break(); });
      tPrev.assign(ti);
      const step2 = F(max(si.x.negate(), 0.0015).div(xy));
      const stepZ = F(select(hz.lessThan(0.98 * H), max(hz.sub(abs(qi.z)), 0.0015).div(zr), big));
      ti.assign(min(ti.add(min(step2, stepZ).mul(0.9)), tMax));
    });
    If(through.greaterThan(0.5), () => {   // bisect the crossing
      Loop(5, () => {
        const mid = F(tPrev.add(ti).mul(0.5));
        If(g(V3(q0.add(rr.mul(mid)))).greaterThan(0), () => { ti.assign(mid); }).Else(() => { tPrev.assign(mid); });
      });
    }).Else(() => { ti.assign(tMax); });
    const e = V3(q0.add(rr.mul(ti)));
    const L = F(ti.add(0.0006));
    const travelled = F(t.add(L));
    const behind = V3(vec3(0));
    If(through.greaterThan(0.5), () => {
      // through the free surface: refract out, feathered into total internal reflection (a silver mirror from below)
      const n2 = normalAt(e);
      const cosI = F(dot(rr, n2));
      const k = F(float(1).sub(float(1.33 * 1.33).mul(float(1).sub(cosI.mul(cosI)))));
      const outDir = V3(normalize(select(k.greaterThan(0), refract(rr, n2.negate(), 1.33), reflect(rr, n2))));
      const refr = beyond(e, outDir, travelled, LIGHT_SIGMA);
      const mirrorDir = V3(reflect(rr, n2));
      const mirror = beyond(e, mirrorDir, travelled, LIGHT_SIGMA);
      const tirColor = V3(mix(mirror.color.mul(exp(SIGMA.mul(min(mirror.distance, 0.3)).negate())), vec3(0.8, 0.88, 0.92), 0.12));
      behind.assign(mix(tirColor, refr.color, smoothstep(0, 0.12, k)));
    }).Else(() => {
      If(e.y.lessThan(0.002), () => {   // the floor: the tank base under the glass, lit through the whole column
        const column = depthBelow(e);
        behind.assign(TANK_BASE.mul(exp(LIGHT_SIGMA.mul(column).mul(-0.35))).mul(caustic(e.x, e.z.mul(3), column)));
      }).ElseIf(e.z.lessThan(-H + 0.001), () => {   // the back pane: the panel right behind it
        behind.assign(beyond(e, rr, travelled, LIGHT_SIGMA).color);
      }).Else(() => {   // front pane or side wall: out into the room
        behind.assign(envAt(rr, 0.08));
      });
    });
    const transmit = V3(exp(SIGMA.mul(L).negate()));
    const depthHere = F(max(s.w, 0));   // depth below the free surface (straight up) where the ray entered
    const glow = V3(SCATTER.mul(exp(LIGHT_SIGMA.mul(depthHere).negate())));
    const body = V3(behind.mul(transmit).add(glow.mul(vec3(1).sub(transmit))));

    // breaking water: aerated (scatters toward white, fine bubble specks), and foam on top; never darkened by depth
    const footprint = F(t.mul(S.pixelAngle));
    const detail = F(float(1).sub(smoothstep(0.003, 0.01, footprint)));
    const aer = F(smoothstep(0.3, 0.8, s.y).mul(0.5).mul(exp(depthHere.mul(-15))));
    const specks = F(smoothstep(0.86, 0.92, mx_noise_float(p.mul(260).add(vec3(0, time.mul(0.25), 0))).mul(0.5).add(0.5)).mul(detail));
    body.assign(mix(body, vec3(0.72, 0.82, 0.86), aer).add(vec3(0.35).mul(specks).mul(aer)));
    const froth = F(mix(float(0.5), mx_noise_float(p.mul(vec3(70, 70, 50)).add(vec3(0, time.mul(0.5), 0))).mul(0.5).add(0.5), detail));
    const foam = F(smoothstep(0.25, 0.7, s.y).mul(smoothstep(0.3, 0.65, froth.add(s.y.mul(0.35))))
      .mul(exp(depthHere.mul(-30))).mul(0.95));
    const foamLit = V3(FOAM_ALBEDO.mul(max(dot(n, S.sunDir), 0).mul(0.2).add(0.9)));
    const water = V3(mix(body, reflected, fresnel).add(specular));
    const color = V3(mix(water, foamLit, foam));
    // the bright waterline where the meniscus meets each pane
    const line = F(smoothstep(H - 0.0025, H - 0.0002, abs(p.z)).mul(float(1).sub(smoothstep(0.0005, 0.004, depthHere)))
      .mul(here.full));
    color.assign(mix(color, WATERLINE, line.mul(0.6)));

    const viewZ = F(cameraViewMatrix.mul(vec4(p.add(u.origin), 1)).z);
    if (look?.depthBias) viewZ.addAssign(look.depthBias);   // scenarios: in front of the water pass
    depth.assign(viewZToPerspectiveDepth(viewZ, cameraNear, cameraFar)).toStack();
    return vec4(color, 1);
  })();
  return { material, u };
}
const unitBox = new THREE.BoxGeometry(1, 1, 1);

// ------------------------------------------------------------------ per-tank view
const f16 = (() => {   // half -> float lookup
  const table = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    table[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return table;
})();

function rng(seed) {   // mulberry32: stable per-particle jitter
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const JITTER = (() => { const r = rng(7), a = new Float32Array(4 * 20000 * 3); for (let i = 0; i < a.length; i++) a[i] = r(); return a; })();

const deep = new THREE.Color(0x1550b0);   // hex is sRGB; stored linear
const foamColor = new THREE.Color(0xdfeaf5);
const signal = new THREE.Color(0xe4572e);  // spray: a drop with fewer than two neighbours (the anti-cheat metric)
const DEEP = [deep.r, deep.g, deep.b], FOAM = [foamColor.r, foamColor.g, foamColor.b];
const SIGNAL = [signal.r, signal.g, signal.b];
const sprayMaterial = new THREE.MeshStandardMaterial({ color: 0xe4572e, roughness: 0.35, metalness: 0 });
// beauty spray: small water drops, a pale teal lens with a darker refracting rim and a specular dot (no shadows)
const dropletMaterial = new THREE.MeshStandardNodeMaterial({
  roughness: 0.04, metalness: 0, transparent: true, depthWrite: false,
});
const dropletRim = pow(float(1).sub(abs(dot(normalView, normalize(positionView.negate())))), 2);
dropletMaterial.colorNode = mix(color(0xcfe9ef), color(0x4f8494), dropletRim);
dropletMaterial.opacityNode = mix(float(0.6), float(0.95), dropletRim);
const sprayMetric = () => $('spraymetric').checked;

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

// ------------------------------------------------------------------ scenario solids, as the renderer draws them
// scenarios_client.js builds the solids (extruded through the slab); the field clips the liquid by them, so they are
// drawn see-through: frosted acrylic, clear acrylic for pipe walls, a near-opaque metal paddle. The liquid inside or
// behind them stays visible. A pipe roof over a solid floor is a clear tube instead (the liquid in it is round).
// clear surfaces read by their rims: opacity rises toward grazing angles (Fresnel)
const rimOpacity = (face, rim) => mix(float(face), float(rim),
  pow(float(1).sub(abs(dot(normalView, normalize(positionView.negate())))), 2));
const seeThrough = (options, face, rim) => {
  const material = new THREE.MeshStandardNodeMaterial({ transparent: true, depthWrite: false, ...options });
  material.opacityNode = rimOpacity(face, rim);
  return material;
};
const SOLID_LOOKS = {
  solid: seeThrough({ color: 0xc9d3d9, roughness: 0.35 }, 0.42, 0.75),
  pipe: seeThrough({ color: 0xbcd9e3, roughness: 0.05 }, 0.24, 0.8),
  paddle: new THREE.MeshStandardMaterial({ color: 0x5f6d78, roughness: 0.35, metalness: 0.4 }),
};
const SOLID_STYLE_BY_COLOR = { 0x4c565e: 'solid', 0xc3cad0: 'pipe', 0x2f3a43: 'paddle' };   // scenarios_client STYLES
const tubeMaterial = seeThrough({ color: 0xbcd9e3, roughness: 0.04, side: THREE.DoubleSide }, 0.1, 0.85);
const glazed = new Set(Object.values(SOLID_LOOKS));

function solidDistance(o, x, y) {   // 2D signed distance to a header obstacle (as the field computes it)
  const [a, b, c, d, e] = o.p;
  if (o.kind === 'box') {
    const cs = Math.cos(e), sn = Math.sin(e), rx = x - a, ry = y - b;
    const qx = Math.abs(cs * rx + sn * ry) - c, qy = Math.abs(cs * ry - sn * rx) - d;
    return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
  }
  const bx = c - a, by = d - b, t = Math.min(1, Math.max(0, ((x - a) * bx + (y - b) * by) / (bx * bx + by * by || 1)));
  return Math.hypot(x - a - bx * t, y - b - by * t) - e;
}

// A pipe-style capsule with a box face parallel to it 2-20 cm away is the roof of a pipe: the tube runs between them.
function findTube(obstacles) {
  const boxes = obstacles.filter((o) => o.kind === 'box');
  for (const roof of obstacles) {
    if (roof.kind !== 'capsule' || roof.style !== 'pipe') continue;
    const [a, b, c, d, r] = roof.p, L = Math.hypot(c - a, d - b), ux = (c - a) / L, uy = (d - b) / L;
    const mx = (a + c) / 2, my = (b + d) / 2;
    let best = null;
    for (const side of [1, -1]) {
      const nx = -uy * side, ny = ux * side;
      for (let gap = 0.002; gap < 0.2; gap += 0.002) {
        const x = mx + nx * (r + gap), y = my + ny * (r + gap);
        if (y < 0 || boxes.some((o) => solidDistance(o, x, y) <= 0)) {
          if (gap >= 0.02 && (!best || gap < best.gap)) best = { gap, nx, ny };
          break;
        }
      }
    }
    if (!best) continue;
    const R = best.gap / 2, off = r + R;
    return { roof, R, a: [a + best.nx * off, b + best.ny * off], b: [c + best.nx * off, d + best.ny * off] };
  }
  return null;
}

// Settled level with solids in the tank: fill from the floor until the free area holds the liquid (n s^2); returns
// the fill height and the liquid's mean height there. Connected vessels settle level, so this is their rest state.
function settledLevel(W, area, obstacles) {
  const dy = 0.002, columns = 240;
  let filled = 0, moment = 0;
  for (let y = dy / 2; y < TANK_HEIGHT; y += dy) {
    let free = 0;
    for (let i = 0; i < columns; i++) {
      const x = (i + 0.5) * W / columns;
      if (obstacles.every((o) => solidDistance(o, x, y) > 0)) free++;
    }
    const strip = free * W / columns * dy;
    if (filled + strip >= area) {
      const part = (area - filled) / strip;
      return { fill: y - dy / 2 + part * dy, mean: (moment + strip * part * y) / area };
    }
    filled += strip; moment += strip * y;
  }
  return { fill: TANK_HEIGHT, mean: moment / Math.max(filled, 1e-9) };
}

// swap the scenario solids to the see-through looks (once per mesh); a tube's roof is not drawn (the tube is)
function glazeSolids(tubes) {
  scene.traverse((o) => {
    if (!o.isMesh || o.geometry?.type !== 'ExtrudeGeometry') return;
    if (!glazed.has(o.material)) {
      const style = SOLID_STYLE_BY_COLOR[o.material.color?.getHex()] ?? 'solid';
      o.material = SOLID_LOOKS[style];
      o.castShadow = style === 'paddle';
      o.renderOrder = 1;   // before the front glass
    }
    if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
    const { min: lo, max: hi } = o.geometry.boundingBox;
    o.visible = !tubes.some(({ roof: { p: [a, b, c, d] } }) =>
      Math.hypot((lo.x + hi.x - a - c) / 2, (lo.y + hi.y - b - d) / 2) < 0.01);
  });
}

class SimView {
  constructor(id) {
    this.id = id;
    this.tank = null;
    this.tankWidth = 0;
    this.offsetX = 0;
    this.mesh = null;       // particle spheres (main scene; shadow caster only in liquid view)
    this.fluid = null;      // ellipsoids spanning the slab depth (fluid scene, liquid view)
    this.spray = null;      // spray drops drawn apart from the liquid surface (liquid view)
    this.field = new SurfaceField();   // surface view: GPU density field of every particle (spray down-weighted)
    this.surface = null;    // surface view: ray-marched box over the tank interior
    this.surfaceFor = null; // the (texture, ruler) the surface material was built for
    this.materialKey = ''; this.materialIds = null;   // per-particle material ids of a scenario
    this.shapeKey = ''; this.tube = null; this.settled = null;   // scenario: clear tube, settled level (scenarioShape)
    this.tubeMesh = null; this.nozzleMesh = null;
    this.fieldMs = 0;
    this.capacity = 0;
    this.stateN = -1; this.resetState = true; this.lastUpdate = 0;   // per-particle spray hysteresis and foam
    this.prev = null; this.cur = null;
    this.arrival = 0; this.interval = 1 / 60;
    this.header = null;
    this.label = document.createElement('div');
    this.label.className = 'tank-label';
    this.label.hidden = true;
    $('labels').appendChild(this.label);
  }

  ensureTank(width) {
    if (this.tank && this.tankWidth === width) return;
    if (this.tank) scene.remove(this.tank);
    this.tank = makeTank(width);
    this.tankWidth = width;
    scene.add(this.tank);
  }

  ensureMeshes(instances) {
    if (this.mesh && this.capacity >= instances) return;
    if (this.mesh) {
      scene.remove(this.mesh); fluidScene.remove(this.fluid); scene.remove(this.spray);
      this.mesh.dispose(); this.fluid.dispose(); this.spray.dispose();
    }
    this.capacity = Math.max(instances, 2048);
    this.mesh = instanced(sphereGeometry, waterMaterial, this.capacity, scene);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.renderOrder = 1;
    this.fluid = instanced(fluidGeometry, liquid?.depthMaterial ?? waterMaterial, this.capacity, fluidScene);
    this.spray = instanced(sphereGeometry, sprayMaterial, this.capacity, scene);
    this.spray.instanceColor.array.fill(1);   // the material carries the colour; instance colours multiply it
    this.xs = new Float32Array(this.capacity);
    this.ys = new Float32Array(this.capacity);
    this.ws = new Float32Array(this.capacity);      // density weight: 1 liquid, FIELD.sprayWeight spray
    this.hold = new Float32Array(this.capacity);    // s left in the spray state after the server's flag clears
    this.foam = new Float32Array(this.capacity);    // per-particle foam, decaying over FIELD.foamDecay
    this.stateN = -1;
  }

  ensureSurface() {   // (re)build the ray-marched material when the field grid or the tank (ruler) changes
    const ruler = this.tank.userData.ruler, tex = this.field.texture;
    if (this.surface && this.surfaceFor?.tex === tex && this.surfaceFor?.ruler === ruler) return;
    if (this.surface) { scene.remove(this.surface); this.surface.material.dispose(); }
    const { material, u } = makeSurfaceMaterial(tex, ruler, null, this.field.materialTexture);
    this.surface = new THREE.Mesh(unitBox, material);
    this.surface.userData.u = u;
    this.surface.frustumCulled = false;
    this.surfaceFor = { tex, ruler };
    scene.add(this.surface);
  }

  materials(runs, n) {   // per-particle material ids from the header's runs [[count, name], ...] (null: all water)
    const key = runs ? JSON.stringify(runs) + n : '';
    if (key !== this.materialKey) {
      this.materialKey = key;
      this.materialIds = runs ? new Uint8Array(n) : null;
      let k = 0;
      for (const [count, name] of runs ?? []) {
        this.materialIds.fill(MATERIAL_IDS[name] ?? 0, k, Math.min(n, k + count));
        k += count;
      }
    }
    return this.materialIds;
  }

  scenarioShape(h) {   // the clear tube (if any) and the settled level, recomputed when the solids or the count change
    const sc = h.scenario, obstacles = sc?.obstacles ?? [];
    const key = JSON.stringify([sc?.moving ? obstacles.map((o) => o.kind) : obstacles, h.n, h.spacing, h.tank_width,
      !!sc?.recycle, sc?.settles]);
    if (key === this.shapeKey) return;
    this.shapeKey = key;
    this.tube = findTube(obstacles);
    this.settled = sc?.recycle || (sc && sc.settles === false) ? null : settledLevel(h.tank_width, h.n * h.spacing * h.spacing, obstacles);
  }

  placeTube(x0) {   // the glass tube mesh along this tank's pipe
    const tube = this.tube;
    if (!tube) { if (this.tubeMesh) this.tubeMesh.visible = false; return; }
    const [ax, ay] = tube.a, [bx, by] = tube.b, L = Math.hypot(bx - ax, by - ay);
    if (!this.tubeMesh) {
      this.tubeMesh = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 48, 1, true), tubeMaterial);
      this.tubeMesh.renderOrder = 1;
      scene.add(this.tubeMesh);
    }
    const r = tube.R + 0.002;
    this.tubeMesh.scale.set(r, L, r);
    this.tubeMesh.rotation.set(0, 0, Math.atan2(by - ay, bx - ax) - Math.PI / 2);
    this.tubeMesh.position.set(x0 + (ax + bx) / 2, (ay + by) / 2, 0);
    this.tubeMesh.visible = true;
  }

  // an inflow's nozzle: a metal stub behind the inlet slot, pointing along the inflow (header "inlet": [x0, y0, x1, y1],
  // "inlet_velocity": [vx, vy], tank metres)
  placeNozzle(x0, sc) {
    const inlet = sc?.inlet, v = sc?.inlet_velocity;
    if (!inlet || !v) { if (this.nozzleMesh) this.nozzleMesh.visible = false; return; }
    if (!this.nozzleMesh) {
      this.nozzleMesh = new THREE.Mesh(new THREE.CylinderGeometry(1, 1.25, 1, 32), frameMaterial);
      this.nozzleMesh.castShadow = true;
      scene.add(this.nozzleMesh);
    }
    const [ax, ay, bx, by] = inlet, speed = Math.hypot(v[0], v[1]) || 1, ux = v[0] / speed, uy = v[1] / speed;
    const r = Math.max(0.008, Math.hypot(bx - ax, by - ay) / 2 + 0.004), length = 0.05;
    this.nozzleMesh.scale.set(r, length, Math.min(r, HALF_DEPTH));
    this.nozzleMesh.rotation.set(0, 0, Math.atan2(uy, ux) - Math.PI / 2);
    this.nozzleMesh.position.set(x0 + (ax + bx) / 2 - ux * length / 2, (ay + by) / 2 - uy * length / 2, 0);
    this.nozzleMesh.visible = true;
  }

  push(frame) {
    const now = performance.now() / 1000;
    if (this.cur && this.cur.n === frame.n && frame.header.frame > this.cur.header.frame) {
      this.interval = 0.8 * this.interval + 0.2 * Math.min(Math.max(now - this.arrival, 1 / 240), 2.0);
      this.prev = this.cur;
    } else {
      this.prev = frame;   // new run / new count / reset: no interpolation across it
      this.resetState = true;
    }
    this.cur = frame;
    this.arrival = now;
    this.header = frame.header;
  }

  setVisible(visible) {
    if (this.tank) this.tank.visible = visible;
    if (this.mesh) { this.mesh.visible = visible; this.fluid.visible = visible; this.spray.visible = visible; }
    if (this.surface && !visible) this.surface.visible = false;
    if (this.tubeMesh && !visible) this.tubeMesh.visible = false;
    if (this.nozzleMesh && !visible) this.nozzleMesh.visible = false;
    if (!visible) this.label.hidden = true;
  }

  update(layersOption, colourMode, mode) {
    const liquidView = mode !== 'particles', surfaceView = mode === 'surface';
    const frame = this.cur;
    if (!frame) return;
    const h = frame.header, n = frame.n, s = h.spacing, W = h.tank_width;
    this.ensureTank(W);
    this.tank.position.x = this.offsetX;
    this.scenarioShape(h);
    const rest = this.tank.userData.rest;   // settled depth: the fluid area (~ n s^2) filled in around any solids
    rest.position.y = Math.min(TANK_HEIGHT - 0.02, this.settled?.fill ?? 0);
    rest.visible = !!this.settled;
    const tick = this.tank.userData.tick;   // where the water is now, on average
    tick.visible = typeof h.mean_height === 'number';
    if (tick.visible) tick.position.y = Math.min(TANK_HEIGHT - 0.02, h.mean_height);
    const layers = liquidView ? 1 : layersOption > 0 ? layersOption : Math.min(4, Math.max(1, Math.ceil(14000 / n)));
    this.ensureMeshes(n * layers);
    const mesh = this.mesh, fluid = this.fluid;
    mesh.material = liquidView ? shadowOnlyMaterial : waterMaterial;
    mesh.castShadow = !surfaceView;   // the surface view casts no particle shadows
    mesh.count = n * layers;
    const metric = sprayMetric();     // orange spray (the anti-cheat metric) only when asked for
    this.spray.material = metric ? sprayMaterial : dropletMaterial;
    this.spray.castShadow = metric && !surfaceView;
    const now = performance.now() / 1000, dt = Math.min(0.1, Math.max(0, now - this.lastUpdate));
    this.lastUpdate = now;
    if (this.resetState || this.stateN !== n) {
      this.hold.fill(0); this.ws.fill(1); this.foam.fill(0);
      this.field.fresh = true;
      this.stateN = n; this.resetState = false;
    }
    const fade = Math.min(1, dt / FIELD.sprayFade), decay = Math.exp(-dt / FIELD.foamDecay);
    const dropRadius = Math.max(0.002, 0.2 * s);
    const a = h.paused ? 1 : Math.min(1, (performance.now() / 1000 - this.arrival) / this.interval);
    const p0 = this.prev.pos, p1 = frame.pos, c = frame.comp, v = frame.speed;
    const m = mesh.instanceMatrix.array, col = mesh.instanceColor.array;
    const fm = fluid.instanceMatrix.array, fc = fluid.instanceColor.array;
    const radius = 0.78 * s * Math.min(1.25, Math.sqrt(2 / layers) + 0.35);
    const fluidRadius = 1.05 * s, fluidHalfDepth = 0.46 * SLAB_DEPTH;
    const x0 = this.offsetX - W / 2;
    const zSpan = SLAB_DEPTH - 2 * radius;
    const sm = this.spray.instanceMatrix.array, sprayRadius = 0.6 * s;
    let fi = 0, si = 0;
    for (let i = 0; i < n; i++) {
      const px = p0[2 * i] + (p1[2 * i] - p0[2 * i]) * a;
      const py = p0[2 * i + 1] + (p1[2 * i + 1] - p0[2 * i + 1]) * a;
      const speedFoam = Math.min(1, Math.max(0, (v[i] - 1.6) / 3.0));
      const compFoam = Math.min(1, Math.max(0, (c[i] - 0.012) / 0.035));
      let f = colourMode === 'speed' ? speedFoam : colourMode === 'comp' ? compFoam : Math.max(speedFoam, compFoam);
      f = Math.sqrt(f);
      const isSpray = c[i] < 0;   // the server marks spray (< 2 neighbours within 1.5 spacings) with -1
      // hysteresis: a particle stays spray for FIELD.sprayHold after the flag clears and its density weight fades
      this.hold[i] = isSpray ? FIELD.sprayHold : Math.max(0, this.hold[i] - dt);
      const sprayNow = this.hold[i] > 0;
      this.ws[i] += ((sprayNow ? FIELD.sprayWeight : 1) - this.ws[i]) * fade;
      this.foam[i] = Math.max(f, this.foam[i] * decay);
      if (liquidView && (surfaceView ? sprayNow : isSpray)) {   // drops in the air, over the liquid surface
        const o = 16 * si++;
        if (metric) {
          sm[o] = sprayRadius; sm[o + 1] = 0; sm[o + 2] = 0; sm[o + 3] = 0;
          sm[o + 4] = 0; sm[o + 5] = sprayRadius; sm[o + 6] = 0; sm[o + 7] = 0;
          sm[o + 8] = 0; sm[o + 9] = 0; sm[o + 10] = sprayRadius; sm[o + 11] = 0;
        } else {   // a small clear droplet, streaked along its velocity over a 60 Hz frame (at most 2.5 cm)
          const vx = (p1[2 * i] - p0[2 * i]) / this.interval, vy = (p1[2 * i + 1] - p0[2 * i + 1]) / this.interval;
          const sp = Math.hypot(vx, vy), ux = sp > 1e-6 ? vx / sp : 0, uy = sp > 1e-6 ? vy / sp : 1;
          const r = dropRadius, along = Math.max(r, Math.min(0.025, sp / 60) / 2);
          sm[o] = ux * along; sm[o + 1] = uy * along; sm[o + 2] = 0; sm[o + 3] = 0;
          sm[o + 4] = -uy * r; sm[o + 5] = ux * r; sm[o + 6] = 0; sm[o + 7] = 0;
          sm[o + 8] = 0; sm[o + 9] = 0; sm[o + 10] = r; sm[o + 11] = 0;
        }
        sm[o + 12] = x0 + px; sm[o + 13] = py; sm[o + 14] = (JITTER[3 * i + 2] - 0.5) * zSpan; sm[o + 15] = 1;
      }
      if (surfaceView) {   // every particle feeds the field
        this.xs[i] = px; this.ys[i] = py;
      } else if (liquidView && !isSpray) {
        const o = 16 * fi;
        fm[o] = fluidRadius; fm[o + 1] = 0; fm[o + 2] = 0; fm[o + 3] = 0;
        fm[o + 4] = 0; fm[o + 5] = fluidRadius; fm[o + 6] = 0; fm[o + 7] = 0;
        fm[o + 8] = 0; fm[o + 9] = 0; fm[o + 10] = fluidHalfDepth; fm[o + 11] = 0;
        fm[o + 12] = x0 + px; fm[o + 13] = py; fm[o + 14] = 0; fm[o + 15] = 1;
        fc[3 * fi] = f; fc[3 * fi + 1] = 0; fc[3 * fi + 2] = 0;
        fi++;
      }
      const tint = isSpray && metric ? SIGNAL : null;
      const r = tint ? tint[0] : DEEP[0] + (FOAM[0] - DEEP[0]) * f;
      const g = tint ? tint[1] : DEEP[1] + (FOAM[1] - DEEP[1]) * f;
      const b = tint ? tint[2] : DEEP[2] + (FOAM[2] - DEEP[2]) * f;
      for (let l = 0; l < layers; l++) {
        const k = l * n + i, j = 3 * (i * 4 + l);
        const o = 16 * k;
        const sc = radius * (0.9 + 0.2 * JITTER[j + 2]);
        m[o] = sc; m[o + 1] = 0; m[o + 2] = 0; m[o + 3] = 0;
        m[o + 4] = 0; m[o + 5] = sc; m[o + 6] = 0; m[o + 7] = 0;
        m[o + 8] = 0; m[o + 9] = 0; m[o + 10] = sc; m[o + 11] = 0;
        m[o + 12] = x0 + px + (layers > 1 ? (JITTER[j] - 0.5) * 0.6 * s : 0);
        m[o + 13] = py + (layers > 1 ? (JITTER[j + 1] - 0.5) * 0.6 * s : 0);
        m[o + 14] = layers > 1 ? ((l + JITTER[j + 2]) / layers - 0.5) * zSpan : (JITTER[j + 2] - 0.5) * zSpan;
        m[o + 15] = 1;
        col[3 * k] = r; col[3 * k + 1] = g; col[3 * k + 2] = b;
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.instanceColor.needsUpdate = true;
    fluid.count = liquidView && !surfaceView ? fi : 0;
    this.spray.count = liquidView ? si : 0;
    if (liquidView && !surfaceView) {
      fluid.instanceMatrix.needsUpdate = true;
      fluid.instanceColor.needsUpdate = true;
    }
    if (liquidView) this.spray.instanceMatrix.needsUpdate = true;
    if (surfaceView) {
      const sc = h.scenario;
      this.field.resize(W, s);
      this.field.setSolids(sc?.obstacles ?? []);
      this.field.request(this.xs, this.ys, this.foam, n, s, this.ws, this.materials(sc?.materials ?? null, n));
      this.fieldMs = this.field.ms;
      this.ensureSurface();
      const u = this.surface.userData.u;
      u.origin.value.set(x0, 0, 0);
      u.size.value.set(W, TANK_HEIGHT);
      u.grid.value.set(this.field.nx, this.field.ny);
      u.eps.value = Math.min(0.5 * this.field.cell, 0.0012);
      u.rest.value = rest.position.y;
      if (this.tube) u.tube.value.set(...this.tube.a, ...this.tube.b);
      u.tubeR.value = this.tube ? this.tube.R : 0;
      this.surface.position.set(this.offsetX, TANK_HEIGHT / 2, 0);
      this.surface.scale.set(W + 0.002, TANK_HEIGHT + 0.002, SLAB_DEPTH + 0.002);
    }
    if (this.surface) this.surface.visible = surfaceView;
    this.placeTube(x0);
    this.placeNozzle(x0, h.scenario);
  }
}
const views = [0, 1, 2, 3].map((i) => new SimView(i));
installObjects({ scene, views, send, tankHeight: TANK_HEIGHT, slabDepth: SLAB_DEPTH });   // objects (drop tool)
installScenarios({ scene, views, send, tankHeight: TANK_HEIGHT, slabDepth: SLAB_DEPTH });   // scenarios

// ------------------------------------------------------------------ socket
let socket = null;
let serverConfig = null;
let catalog = [];
let hello = null;

function parseFrame(buffer) {
  const dv = new DataView(buffer);
  const hl = dv.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, hl)));
  const n = header.n, off = 4 + hl;
  const pos = new Float32Array(buffer, off, 2 * n);
  const ch = new Uint16Array(buffer, off + 8 * n, n), sh = new Uint16Array(buffer, off + 10 * n, n);
  const comp = new Float32Array(n), speed = new Float32Array(n);
  for (let i = 0; i < n; i++) { comp[i] = f16[ch[i]]; speed[i] = f16[sh[i]]; }
  return { header, n, pos, comp, speed };
}

function setConn(state) {
  const el = $('conn');
  el.textContent = state;
  el.className = `state-${state}`;
}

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
      if (msg.catalog) { catalog = msg.catalog; $('rescan').textContent = 'Refresh models'; buildTanks(); }
      if (msg.config) applyConfig(msg.config);
      scenarioMessage(msg);   // scenarios
      return;
    }
    const frame = parseFrame(event.data);
    views[frame.header.sim]?.push(frame);
  };
}

function send(obj) {
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(obj));
}

// ------------------------------------------------------------------ controls
function options(select, items) {
  select.innerHTML = '';
  for (const [value, text] of items) {
    const o = document.createElement('option');
    o.value = value; o.textContent = text;
    select.appendChild(o);
  }
}

function fillStatic(msg) {
  options($('scene'), msg.scenes.map((s) => [s, s]));
  options($('particles'), msg.counts.map((c) => [c, c.toLocaleString()]));
}

const STEPPER_NAMES = { engine: 'PTX engine', torch: 'PyTorch', reference: 'exact reference (recorded playback)', pbf: 'classical PBF' };
const checkpointInfo = (path) => catalog.flatMap((r) => r.checkpoints).find((c) => c.path === path);

function checkpointSelect(value) {
  const select = document.createElement('select');
  for (const run of catalog) {
    const group = document.createElement('optgroup');
    group.label = `${run.run}  (${run.shape}${run.engine ? '' : ', slow path'})`;
    for (const c of run.checkpoints) {
      const o = document.createElement('option');
      o.value = c.path;
      o.textContent = `${run.run} @ ${c.step ?? '?'}${c.final ? ' final' : ''}`;
      group.appendChild(o);
    }
    select.appendChild(group);
  }
  select.value = value;
  return select;
}

let tankRowsKey = '';
function buildTanks() {
  if (!serverConfig || !catalog.length || !hello) return;
  const key = JSON.stringify([serverConfig.slots, catalog.map((r) => r.checkpoints.length)]);
  if (key === tankRowsKey) return;
  tankRowsKey = key;
  $('ntanks').value = String(serverConfig.slots.length);
  const box = $('tanks');
  box.innerHTML = '';
  serverConfig.slots.forEach((slot, i) => {
    const div = document.createElement('div');
    div.className = 'tank';
    div.innerHTML = `<div class="title">Tank ${i + 1}</div>`;
    const stepper = document.createElement('select');
    options(stepper, hello.steppers.map((s) => [s, STEPPER_NAMES[s] ?? s]));
    stepper.value = slot.stepper;
    const k = document.createElement('select');
    options(k, hello.iterations.map((x) => [x, `K=${x}`]));
    k.value = String(slot.K);
    const ck = checkpointSelect(slot.checkpoint);
    const info = checkpointInfo(slot.checkpoint);
    const line = (name, el) => { const l = document.createElement('label'); l.textContent = name; l.appendChild(el); div.appendChild(l); };
    line('stepper', stepper);
    line('checkpoint', ck);
    line('iterations', k);
    ck.disabled = k.disabled = slot.stepper === 'reference';
    if (info && slot.stepper === 'engine' && !info.engine) {
      const warn = document.createElement('div');
      warn.className = 'note';
      warn.textContent = `slow path: the engine cannot run ${info.shape}`;
      div.appendChild(warn);
    }
    const commit = () => sendSlots((slots) => { slots[i] = { stepper: stepper.value, checkpoint: ck.value, K: Number(k.value) }; });
    stepper.onchange = ck.onchange = k.onchange = commit;
    box.appendChild(div);
  });
}

function sendSlots(edit) {
  const slots = serverConfig.slots.map((s) => ({ ...s }));
  edit(slots);
  send({ cmd: 'slots', slots });
}

function applyConfig(config) {
  serverConfig = config;
  $('scene').value = config.scene;
  $('particles').value = String(config.count);
  $('speed').value = config.fast ? 'fast' : config.rate === 0.5 ? 'half' : 'rt';
  $('lockstep').checked = config.lockstep;
  $('pause').textContent = config.paused ? 'Resume' : 'Pause';
  buildTanks();
}

$('scene').onchange = (e) => send({ cmd: 'set', scene: e.target.value });
$('particles').onchange = (e) => send({ cmd: 'set', count: Number(e.target.value) });
$('speed').onchange = (e) => send({ cmd: 'set', fast: e.target.value === 'fast', rate: e.target.value === 'half' ? 0.5 : 1.0 });
$('lockstep').onchange = (e) => send({ cmd: 'set', lockstep: e.target.checked });
$('reset').onclick = () => send({ cmd: 'reset' });
$('pause').onclick = () => send({ cmd: 'set', paused: !(serverConfig?.paused) });
$('step').onclick = () => send({ cmd: 'step' });
$('rescan').onclick = () => { $('rescan').textContent = 'Scanning...'; send({ cmd: 'rescan' }); };
$('ntanks').onchange = (e) => sendSlots((slots) => {
  const want = Number(e.target.value);
  while (slots.length < want) slots.push({ ...slots[slots.length - 1] });
  slots.length = want;
});
// Page-side options (view, colour, depth layers, camera) persist across reloads; the server keeps the sim config.
const SAVED = 'nefo-viewer3d';
const saved = (() => { try { return JSON.parse(localStorage.getItem(SAVED)) || {}; } catch { return {}; } })();
const savePage = () => localStorage.setItem(SAVED, JSON.stringify({
  view: $('view').value, colour: $('colour').value, layers: $('layers').value, spraymetric: sprayMetric(),
  camera: camera.position.toArray(), target: controls.target.toArray(), layout: framedFor }));
for (const id of ['view', 'colour', 'layers']) {
  const el = $(id);
  const want = params.get(id) ?? saved[id];   // ?view=particles etc. overrides the saved choice
  if (want && [...el.options].some((o) => o.value === want)) el.value = want;
  el.addEventListener('change', savePage);
}
$('spraymetric').checked = params.has('spraymetric') || saved.spraymetric === true;   // off by default
$('spraymetric').addEventListener('change', () => { savePage(); updateLegend(); });
let restoreCamera = saved.camera && saved.target ? saved : null;   // applied by frameCamera for the same layout
controls.addEventListener('end', savePage);
if (!liquid) {   // the splat path failed to build: drop its option
  $('view').querySelector('option[value="splats"]')?.remove();
  if ($('view').value === 'splats') $('view').value = 'surface';
}

let framedFor = null;
function layout() {   // tanks side by side, centred; reframe the camera when the layout changes
  const count = serverConfig?.slots.length ?? 1;
  const W = views[0].header?.tank_width ?? 1.6;
  const total = count * W + (count - 1) * TANK_GAP;
  views.forEach((view, i) => { view.offsetX = -total / 2 + W / 2 + i * (W + TANK_GAP); });
  const scenario = views[0].header?.scenario?.name ?? '';
  const key = `${count}:${W}:${scenario}:${innerWidth}x${innerHeight}`;
  if (key !== framedFor) { framedFor = key; frameCamera(total, !!scenario); }
}

// the larger screen area the panels leave open: below both panels, or left of the controls; with the whole tank to
// show (scenarios: reservoirs and inflows sit high up), between the two panels when that is wide enough
function freeRegion(whole = false) {
  const hud = $('hud').getBoundingClientRect(), panel = $('controls').getBoundingClientRect();
  const below = { x: 0, y: Math.max(hud.bottom, panel.bottom) + 8, w: innerWidth };
  below.h = innerHeight - below.y;
  const left = { x: 0, y: 0, w: panel.left - 8, h: innerHeight };
  const between = { x: hud.right + 8, y: 0, w: panel.left - hud.right - 16, h: innerHeight };
  const best = whole && between.w >= 600 ? between : below.w * below.h > left.w * left.h ? below : left;
  return best.w > 200 && best.h > 200 ? best : { x: 0, y: 0, w: innerWidth, h: innerHeight };
}

// fit the tank(s) into the open screen area, keep the view direction: the lower tank, where a dam break's water is,
// or (scenarios: solids, inflows and reservoirs fill the tank) the whole tank
function frameCamera(width, whole = false) {
  const region = freeRegion(whole);
  camera.setViewOffset(innerWidth, innerHeight, innerWidth / 2 - (region.x + region.w / 2),
    innerHeight / 2 - (region.y + region.h / 2), innerWidth, innerHeight);
  const t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
  const tanH = t * region.w / innerHeight, tanV = t * region.h / innerHeight;
  const distance = Math.max((0.53 * width + 0.05) / tanH, (whole ? 0.66 : 0.34) / tanV);
  if (restoreCamera && restoreCamera.layout === framedFor) {   // first framing after a reload: keep the saved view
    camera.position.fromArray(restoreCamera.camera);
    controls.target.fromArray(restoreCamera.target);
    restoreCamera = null;
    controls.update();
    return;
  }
  restoreCamera = null;
  controls.target.set(0, whole ? 0.5 : 0.22, 0);
  const elevation = THREE.MathUtils.degToRad(whole ? 14 : 20), azimuth = THREE.MathUtils.degToRad(20);
  const dir = new THREE.Vector3(Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation),
    Math.cos(azimuth) * Math.cos(elevation));
  camera.position.copy(controls.target).addScaledVector(dir, distance);
  controls.update();
  savePage();
}

// ------------------------------------------------------------------ poke (drag = push, click = splash), every tank
const raycaster = new THREE.Raycaster();
const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const pointer = new THREE.Vector2();
const ring = new THREE.Mesh(new THREE.RingGeometry(0.085, 0.1, 48),
  new THREE.MeshBasicMaterial({ color: 0x1550b0, transparent: true, opacity: 0.6, depthTest: false }));
ring.renderOrder = 5;
ring.visible = false;
scene.add(ring);
const POKE_RADIUS = 0.1;
let poke = null;

function simHit(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const p = raycaster.ray.intersectPlane(plane, new THREE.Vector3());
  if (!p) return null;
  for (const view of views) {
    if (!view.cur || !view.tank?.visible) continue;
    const W = view.header.tank_width;
    const x = p.x - (view.offsetX - W / 2);
    if (x >= -0.02 && x <= W + 0.02 && p.y >= -0.05 && p.y <= TANK_HEIGHT) return { x, y: p.y, world: p };
  }
  return null;
}

renderer.domElement.addEventListener('pointerdown', (event) => {
  if (event.button !== 0 || event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
  const hit = simHit(event);
  if (!hit) return;
  controls.enabled = false;
  renderer.domElement.setPointerCapture(event.pointerId);
  poke = { ...hit, t: performance.now(), moved: 0, lastSend: 0 };
}, { capture: true });

renderer.domElement.addEventListener('pointermove', (event) => {
  const hit = simHit(event);
  ring.visible = !!hit;
  if (hit) ring.position.set(hit.world.x, hit.world.y, SLAB_DEPTH / 2 + 0.02);
  if (!poke || !hit) return;
  const now = performance.now();
  const dt = Math.max((now - poke.t) / 1000, 1 / 240);
  const dx = hit.x - poke.x, dy = hit.y - poke.y;
  poke.moved += Math.hypot(dx, dy);
  if (now - poke.lastSend > 33) {
    send({ cmd: 'poke', x: hit.x, y: hit.y, vx: dx / dt, vy: dy / dt, r: POKE_RADIUS });
    poke.lastSend = now;
  }
  poke.x = hit.x; poke.y = hit.y; poke.t = now;
});

function endPoke() {
  if (poke && poke.moved < 0.01 && !dropItem(poke))   // objects (drop tool): with an item picked, a click drops it
    send({ cmd: 'poke', x: poke.x, y: poke.y, r: 1.4 * POKE_RADIUS, blast: true, strength: 2.5 });
  poke = null;
  controls.enabled = true;
}
renderer.domElement.addEventListener('pointerup', endPoke);
renderer.domElement.addEventListener('pointercancel', endPoke);
renderer.domElement.addEventListener('pointerleave', () => { ring.visible = false; });

// ------------------------------------------------------------------ HUD and tank labels
let frames = 0, fps = 0, fpsSince = performance.now(), hudSince = 0;
let gpuMs = null, timestampPending = false, framesSinceResolve = 0;
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '-' : Number(v).toFixed(d));

function modelName(h) {
  if (h.requested === 'reference') return 'EXACT REFERENCE (recorded playback)';
  const info = checkpointInfo(h.checkpoint);
  return info ? `${info.label.replace(' (final)', '')}${info.final ? ' final' : ''}` : h.checkpoint;
}

function tankLabel(view) {
  const h = view.header;
  const time = h.mode === 'reference' ? (h.note || 'recorded playback')
    : h.step_ms === null ? (h.frame === 0 ? 'first step running' : '')
    : (h.step_ms >= 1000 ? `${fmt(h.step_ms / 1000, 1)} s per step` : `${fmt(h.step_ms)} ms per step`)
      + (h.budget_pct === null ? '' : `, <span class="${h.budget_pct > 100 ? 'warn' : ''}">${fmt(h.budget_pct, 0)}% of the 4 ms budget</span>`);
  const how = h.mode === 'engine' ? '' : h.mode === 'torch' ? '<span class="slow">PyTorch slow path</span><br>' : '';
  const settled = view.settled ? ` <span class="dim">(settled ${fmt(view.settled.mean, 2)})</span>` : '';   // mean height at rest
  const spray = h.isolated === null ? 'spray -'
    : `<span class="${h.isolated > 0.02 ? 'warn' : ''}">spray ${fmt(100 * h.isolated, 1)}%</span>`;
  return `<b>${modelName(h)}</b>${h.K ? ` <span class="k">K=${h.K}${h.J ? ` + ${h.J} Jacobi` : ''}${h.limit ? ' + energy limiter' : ''}${h.damp && h.damp !== 1 ? ` + damping ${h.damp}` : ''}</span>` : ''}<br>${how}${time}<br>`
    + `${spray}, mean height ${fmt(h.mean_height, 2)} m${settled}, t ${fmt(h.t, 1)} s`
    + (h.diverged ? '<br><span class="warn">stopped: press Reset</span>' : '');
}

function updateLegend() { $('spraylegend').hidden = !sprayMetric(); }
updateLegend();

function updateHud() {
  $('fps').textContent = `${fps.toFixed(0)} fps`;
  $('gpums').textContent = gpuMs === null ? (isWebGPU ? 'n/a' : 'n/a (WebGL2)') : `${fmt(gpuMs, 2)} ms/frame`;
  const view = viewMode();
  $('viewname').textContent = view === 'surface' ? 'liquid surface (ray-marched field)'
    : view === 'splats' ? 'liquid (screen-space splats)' : 'particles';
  $('fieldms').textContent = view === 'surface' ? `GPU, ${fmt(fieldMs, 2)} ms/frame CPU to encode` : '-';
  const h = views[0].header;
  if (!h) return;
  $('count').textContent = `${h.scene} · ${h.n.toLocaleString()} particles`;
  const mode = h.paused ? 'paused' : h.fast ? 'max speed' : h.rate === 0.5 ? 'half real time' : 'real time';
  $('simtime').textContent = `${fmt(h.t, 2)} s · ${mode}${h.lockstep ? ' · lockstep' : ''}`;
  const count = serverConfig?.slots.length ?? 1;
  $('note').textContent = views.slice(0, count).map((v) => v.header?.note ? `Tank ${v.id + 1}: ${v.header.note}` : '').filter(Boolean).join('\n');
}

function placeLabel(view) {
  const el = view.label;
  if (!view.cur || !view.tank?.visible) { el.hidden = true; return; }
  const p = new THREE.Vector3(view.offsetX, TANK_HEIGHT + 0.03, 0).project(camera);
  el.hidden = p.z > 1;
  el.innerHTML = tankLabel(view);
  // anchored at its bottom centre above the tank, kept clear of the two panels and the top of the screen
  const w = el.offsetWidth, hud = $('hud').getBoundingClientRect(), panel = $('controls').getBoundingClientRect();
  let x = (p.x * 0.5 + 0.5) * innerWidth;
  if (panel.left - hud.right > w + 16) x = Math.min(Math.max(x, hud.right + 8 + w / 2), panel.left - 8 - w / 2);
  el.style.left = `${x}px`;
  el.style.top = `${Math.max((-p.y * 0.5 + 0.5) * innerHeight, el.offsetHeight + 8)}px`;
}

const viewMode = () => {   // the surface field runs on WebGPU only: the WebGL2 fallback shows particles
  const view = $('view').value === 'splats' && !liquid ? 'surface' : $('view').value;
  return view === 'surface' && !isWebGPU ? 'particles' : view;
};
let fieldMs = 0;

// ------------------------------------------------------------------ loop
function render() {
  const now = performance.now();
  frames++;
  if (now - fpsSince >= 1000) { fps = (frames * 1000) / (now - fpsSince); frames = 0; fpsSince = now; }
  layout();
  const count = serverConfig?.slots.length ?? 1;
  const layersOption = Number($('layers').value), colour = $('colour').value, mode = viewMode();
  let spacing = 0.0133;
  views.forEach((view, i) => {
    const on = i < count && !!view.cur;
    view.setVisible(on);
    if (on) { view.update(layersOption, colour, mode); spacing = view.header.spacing; }
  });
  updateObjects(views, count);   // objects (drop tool)
  updateScenarios(views, count, mode);   // scenarios
  glazeSolids(views.filter((view, i) => i < count && view.tube).map((view) => view.tube));
  if (mode === 'surface') {
    const total = views.reduce((sum, view, i) => sum + (i < count && view.cur ? view.fieldMs : 0), 0);
    fieldMs = 0.9 * fieldMs + 0.1 * total;
    surfaceShared.sunDir.value.copy(sun.position).normalize();
    surfaceShared.envScale.value = scene.environmentIntensity;
    surfaceShared.pixelAngle.value = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)
      / renderer.getDrawingBufferSize(new THREE.Vector2()).y;
  }
  controls.update();
  if (mode === 'splats') {
    const radius = 1.05 * spacing;
    // accumulated |n.z| per covering ellipsoid ~ (pi r^2 / s^2) x 2/3 for a full slab -> slab depth in metres
    liquid.render(radius, SLAB_DEPTH / (Math.PI * (radius / spacing) ** 2 * 0.67));
  } else {
    renderer.setRenderTarget(null);
    renderer.render(scene, camera);
  }
  framesSinceResolve++;
  if (isWebGPU && !timestampPending) {   // GPU time of every render pass since the last resolve, per frame
    timestampPending = true;
    const frameCount = framesSinceResolve;
    framesSinceResolve = 0;
    renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER)
      .then((ms) => {
        if (typeof ms !== 'number' || !(ms > 0)) return;
        const perFrame = ms / frameCount;
        gpuMs = gpuMs === null ? perFrame : 0.9 * gpuMs + 0.1 * perFrame;
      })
      .catch(() => {})
      .finally(() => { timestampPending = false; });
  }
  if (now - hudSince > 200) {
    hudSince = now;
    updateHud();
    views.forEach((view, i) => (i < count ? placeLabel(view) : (view.label.hidden = true)));
  }
}

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

connect();
renderer.setAnimationLoop(render);
