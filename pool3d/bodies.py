"""3D rigid bodies for the pool: spheres, boxes and logs (capsules), struct-of-arrays in numpy.

World frame: x across the pool width (-POOL_W/2..POOL_W/2), y up (floor at 0), z across the pool depth
(-POOL_D/2..POOL_D/2). Every body:
- gravity;
- buoyancy rho_w g V f at the centre of buoyancy, with f the submerged fraction of its volume samples (the water
  line per slice comes from the fluid, see server.Pool.waterlines);
- implicit drag toward the local fluid velocity (linear + quadratic, weighted by f) and angular damping;
- the impulse the fluid particles took when the body pushed them (momentum exchange from the GPU obstacle pass);
- contacts against the floor, the four walls and the other bodies (proxy spheres, Jacobi impulses with restitution
  and friction).
"""

import numpy as np

GRAVITY = 9.81
RHO_WATER = 1000.0
RESTITUTION = 0.35
FRICTION = 0.4
DRAG_CD = 0.9
DRAG_LINEAR = 0.15          # m/s: linear drag term (rho A k v)
ANGULAR_DAMPING = 5.0       # 1/s at full submersion
EXCHANGE = 0.15             # share of the particle impulse handed back to the body: the particles' push against a
                            # floating body is already its buoyancy, so most of it would be counted twice
FLUID_FOLLOW = 0.5          # drag pulls toward this share of the shell fluid velocity (the shell is partly fluid the
                            # body itself just pushed, which moves with the body)
SAMPLES = 96                # volume samples per body (buoyancy)

KINDS = {
    "ball":   {"shape": "sphere", "radius": 0.075, "density": 280.0},
    "stone":  {"shape": "sphere", "radius": 0.055, "density": 2600.0},
    "crate":  {"shape": "box", "half": (0.08, 0.07, 0.08), "density": 480.0},
    "log":    {"shape": "capsule", "radius": 0.045, "half_len": 0.17, "density": 640.0},
    "pebble": {"shape": "sphere", "radius": 0.028, "density": 2500.0},     # rain
    "bead":   {"shape": "sphere", "radius": 0.032, "density": 380.0},      # rain
}
SHAPE_CODE = {"sphere": 0, "capsule": 0, "box": 1}   # spheres are capsules of zero length on the GPU


def _shape(kind):
    spec = KINDS[kind]
    radius = spec.get("radius", 0.0)
    half_len = spec.get("half_len", 0.0)
    half = np.array(spec.get("half", (0.0, 0.0, 0.0)), np.float64)
    if spec["shape"] == "box":
        volume = 8 * half.prod()
        a, b, c = half
        inertia_unit = np.array([b * b + c * c, a * a + c * c, a * a + b * b]) / 3.0
        bound = float(np.linalg.norm(half))
        area = 4 * float(np.sort(half)[1:].prod())          # largest face
        proxy_r = 0.5 * half.min()
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
        proxies = np.vstack([corners * (half - proxy_r), np.zeros((1, 3))])
        proxy_radius = np.array([proxy_r] * 8 + [half.min()])
    else:
        volume = np.pi * radius ** 2 * 2 * half_len + 4 / 3 * np.pi * radius ** 3
        if half_len == 0:
            inertia_unit = np.full(3, 0.4 * radius ** 2)
        else:
            length = 2 * half_len + radius
            inertia_unit = np.array([0.5 * radius ** 2, (3 * radius ** 2 + length ** 2) / 12,
                                     (3 * radius ** 2 + length ** 2) / 12])
        bound = half_len + radius
        area = np.pi * radius ** 2 + 2 * radius * 2 * half_len
        ts = np.linspace(-half_len, half_len, 5) if half_len > 0 else np.zeros(1)
        proxies = np.stack([ts, np.zeros_like(ts), np.zeros_like(ts)], 1)
        proxy_radius = np.full(len(ts), radius)
    # volume samples (deterministic per kind): rejection sampling in the bounding box
    rng = np.random.default_rng(sum(ord(ch) for ch in kind))
    ext = half if spec["shape"] == "box" else np.array([half_len + radius, radius, radius])
    points = []
    while len(points) < SAMPLES:
        p = (rng.random(3) * 2 - 1) * ext
        if spec["shape"] == "box":
            inside = True
        else:
            q = p.copy()
            q[0] -= np.clip(q[0], -half_len, half_len)
            inside = np.linalg.norm(q) <= radius
        if inside:
            points.append(p)
    return {"shape": spec["shape"], "code": SHAPE_CODE[spec["shape"]], "radius": radius, "half_len": half_len,
            "half": half, "volume": volume, "mass": spec["density"] * volume,
            "inertia": spec["density"] * volume * inertia_unit, "bound": bound, "area": area,
            "proxies": proxies, "proxy_radius": proxy_radius, "samples": np.array(points)}


SHAPES = {kind: _shape(kind) for kind in KINDS}


def random_rotation(rng, tilt=0.35):
    """Random yaw and a small random tilt."""
    yaw = rng.uniform(0, 2 * np.pi)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return _rodrigues(axis * rng.uniform(0, tilt)) @ _rodrigues(np.array([0.0, yaw, 0.0]))


def _rodrigues(w):
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def _rodrigues_batch(w):
    theta = np.linalg.norm(w, axis=1)
    k = w / np.maximum(theta, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(theta)[:, None, None], np.cos(theta)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * K @ K


class Bodies:
    """All rigid bodies (struct of arrays). Rebuilt on add/remove (rare); stepped every frame."""

    def __init__(self, pool_w, pool_d):
        self.half_w, self.half_d = pool_w / 2, pool_d / 2
        self.next_id = 1
        self.kinds, self.ids, self.rain = [], [], []
        self.pos = np.zeros((0, 3))
        self.vel = np.zeros((0, 3))
        self.rot = np.zeros((0, 3, 3))
        self.omega = np.zeros((0, 3))
        self.submerged = np.zeros(0)
        self._static()

    def __len__(self):
        return len(self.ids)

    def _static(self):
        shapes = [SHAPES[k] for k in self.kinds]
        f = lambda key: np.array([s[key] for s in shapes], np.float64)
        m = len(shapes)
        self.code = np.array([s["code"] for s in shapes], np.int64)
        self.radius = f("radius") if m else np.zeros(0)
        self.half_len = f("half_len") if m else np.zeros(0)
        self.half = f("half").reshape(m, 3)
        self.mass = f("mass") if m else np.zeros(0)
        self.volume = f("volume") if m else np.zeros(0)
        self.inertia = f("inertia").reshape(m, 3)
        self.bound = f("bound") if m else np.zeros(0)
        self.area = f("area") if m else np.zeros(0)
        self.samples = f("samples").reshape(m, SAMPLES, 3)
        self.proxy_local = np.concatenate([s["proxies"] for s in shapes]) if m else np.zeros((0, 3))
        self.proxy_r = np.concatenate([s["proxy_radius"] for s in shapes]) if m else np.zeros(0)
        self.proxy_owner = np.concatenate([np.full(len(s["proxies"]), i) for i, s in enumerate(shapes)]) if m else np.zeros(0, np.int64)

    def add(self, kind, pos, rot, vel=(0, 0, 0), omega=(0, 0, 0), rain=False):
        self.kinds.append(kind)
        self.ids.append(self.next_id)
        self.rain.append(rain)
        self.next_id += 1
        self.pos = np.vstack([self.pos, np.asarray(pos, np.float64)[None]])
        self.vel = np.vstack([self.vel, np.asarray(vel, np.float64)[None]])
        self.rot = np.concatenate([self.rot, np.asarray(rot, np.float64)[None]])
        self.omega = np.vstack([self.omega, np.asarray(omega, np.float64)[None]])
        self.submerged = np.append(self.submerged, 0.0)
        self._static()

    def remove(self, index):
        keep = np.ones(len(self.ids), bool)
        keep[index] = False
        self.kinds = [k for k, ok in zip(self.kinds, keep) if ok]
        self.ids = [k for k, ok in zip(self.ids, keep) if ok]
        self.rain = [k for k, ok in zip(self.rain, keep) if ok]
        self.pos, self.vel, self.rot, self.omega = self.pos[keep], self.vel[keep], self.rot[keep], self.omega[keep]
        self.submerged = self.submerged[keep]
        self._static()

    def clear(self):
        self.remove(np.arange(len(self.ids)))

    # ------------------------------------------------------------------ GPU obstacle table

    def table(self):
        """(M, 24) float32: centre 3, rotation 9 (row-major, columns = local axes), box half 3, radius, half length,
        is box, velocity 3, angular velocity 3."""
        m = len(self.ids)
        t = np.zeros((m, 24), np.float32)
        if m:
            t[:, 0:3] = self.pos
            t[:, 3:12] = self.rot.reshape(m, 9)
            t[:, 12:15] = self.half
            t[:, 15] = self.radius
            t[:, 16] = self.half_len
            t[:, 17] = self.code
            t[:, 18:21] = self.vel
            t[:, 21:24] = self.omega
        return t

    def world_samples(self):
        return self.pos[:, None] + np.einsum("mij,mnj->mni", self.rot, self.samples)

    # ------------------------------------------------------------------ dynamics

    def inv_inertia_world(self):
        return np.einsum("mij,mj,mkj->mik", self.rot, 1.0 / self.inertia, self.rot)

    def step(self, dt, fluid, substeps=2):
        """fluid: {"f": (M,) submerged fraction, "cb": (M,3) centre of buoyancy, "u": (M,3) local fluid velocity,
        "impulse": (M,3) and "torque": (M,3) handed over by the particles this frame}."""
        m = len(self.ids)
        if not m:
            return
        f = fluid["f"]
        self.submerged = f
        buoy = np.zeros((m, 3))
        buoy[:, 1] = RHO_WATER * self.volume * f * GRAVITY
        torque = np.cross(fluid["cb"] - self.pos, buoy)
        # momentum exchange with the particles (impact), bounded per frame
        dv = EXCHANGE * fluid["impulse"] / self.mass[:, None]
        norm = np.linalg.norm(dv, axis=1, keepdims=True)
        dv *= np.minimum(1.0, 0.5 / np.maximum(norm, 1e-9))
        self.vel += dv
        iw = self.inv_inertia_world()
        dw = EXCHANGE * np.einsum("mij,mj->mi", iw, fluid["torque"])
        self.omega += np.clip(dw, -5, 5)
        h = dt / substeps
        for _ in range(substeps):
            iw = self.inv_inertia_world()
            self.vel += h * (buoy / self.mass[:, None])
            self.vel[:, 1] -= h * GRAVITY
            self.omega += h * np.einsum("mij,mj->mi", iw, torque)
            # implicit drag toward the fluid velocity, weighted by the submerged fraction
            u = FLUID_FOLLOW * fluid["u"]
            rel = self.vel - u
            c = f * RHO_WATER * self.area * (0.5 * DRAG_CD * np.linalg.norm(rel, axis=1) + DRAG_LINEAR)
            self.vel = u + rel / (1 + c * h / self.mass)[:, None]
            self.omega /= (1 + f * ANGULAR_DAMPING * h)[:, None]
            self.omega /= 1 + 0.2 * h                       # air
            self._contacts(h)
            self.pos += h * self.vel
            self.rot = _rodrigues_batch(h * self.omega) @ self.rot
            u, _, vt = np.linalg.svd(self.rot)
            self.rot = u @ vt

    def _contacts(self, h):
        """Floor, walls and body-body contacts on proxy spheres: one Jacobi pass of impulses (restitution, friction)
        plus a positional correction, averaged over each body's contacts."""
        owner, r = self.proxy_owner, self.proxy_r
        world = self.pos[owner] + np.einsum("pij,pj->pi", self.rot[owner], self.proxy_local)
        planes = ((np.array([0, 1.0, 0]), 0.0), (np.array([1.0, 0, 0]), -self.half_w),
                  (np.array([-1.0, 0, 0]), -self.half_w), (np.array([0, 0, 1.0]), -self.half_d),
                  (np.array([0, 0, -1.0]), -self.half_d))
        A, B, N, P, D = [], [], [], [], []      # body a, body b (-1: static), normal (onto a), point, depth
        for n, offset in planes:
            depth = r - (world @ n - offset)
            hit = np.nonzero(depth > 0)[0]
            for p in hit:
                A.append(owner[p]); B.append(-1); N.append(n); P.append(world[p] - n * r[p]); D.append(depth[p])
        if len(self.ids) > 1:
            diff = world[:, None] - world[None]
            dist = np.linalg.norm(diff, axis=2)
            close = (dist < r[:, None] + r[None]) & (owner[:, None] < owner[None])
            for i, j in zip(*np.nonzero(close)):
                n = diff[i, j] / max(dist[i, j], 1e-9)
                A.append(owner[i]); B.append(owner[j]); N.append(n)
                P.append(world[i] - n * r[i]); D.append(r[i] + r[j] - dist[i, j])
        if not A:
            return
        A, B, N, P, D = np.array(A), np.array(B), np.array(N), np.array(P), np.array(D)
        count = np.bincount(np.concatenate([A, B[B >= 0]]), minlength=len(self.ids)).astype(np.float64)
        iw = self.inv_inertia_world()
        inv_m = 1.0 / self.mass
        ra = P - self.pos[A]
        va = self.vel[A] + np.cross(self.omega[A], ra)
        dyn = B >= 0
        Bc = np.where(dyn, B, 0)
        rb = P - self.pos[Bc]
        vb = np.where(dyn[:, None], self.vel[Bc] + np.cross(self.omega[Bc], rb), 0.0)
        rel = va - vb
        vn = (rel * N).sum(1)
        kn = inv_m[A] + (np.cross(np.einsum("cij,cj->ci", iw[A], np.cross(ra, N)), ra) * N).sum(1)
        kn += np.where(dyn, inv_m[Bc] + (np.cross(np.einsum("cij,cj->ci", iw[Bc], np.cross(rb, N)), rb) * N).sum(1), 0)
        bounce = np.where(vn < -0.3, RESTITUTION, 0.0)
        jn = np.where(vn < 0, -(1 + bounce) * vn / kn, 0.0)
        vt = rel - vn[:, None] * N
        vt_len = np.linalg.norm(vt, axis=1)
        jt = np.minimum(FRICTION * jn, vt_len / np.maximum(kn, 1e-9))
        tdir = vt / np.maximum(vt_len, 1e-9)[:, None]
        J = jn[:, None] * N - jt[:, None] * tdir
        share = 1.0 / np.maximum(count, 1.0)
        Ja = J * share[A][:, None]
        dv = np.zeros_like(self.vel)
        dw = np.zeros_like(self.omega)
        dp = np.zeros_like(self.pos)
        np.add.at(dv, A, Ja * inv_m[A][:, None])
        np.add.at(dw, A, np.einsum("cij,cj->ci", iw[A], np.cross(ra, Ja)))
        np.add.at(dp, A, 0.8 * N * D[:, None] * share[A][:, None])
        if dyn.any():
            a = np.nonzero(dyn)[0]
            Jb = J[a] * share[B[a]][:, None]
            np.add.at(dv, B[a], -Jb * inv_m[B[a]][:, None])
            np.add.at(dw, B[a], -np.einsum("cij,cj->ci", iw[B[a]], np.cross(rb[a], Jb)))
            np.add.at(dp, A[a], -0.4 * N[a] * D[a][:, None] * share[A[a]][:, None])   # split the push between both
            np.add.at(dp, B[a], -0.4 * N[a] * D[a][:, None] * share[B[a]][:, None])
        self.vel += dv
        self.omega += dw
        self.pos += dp

    def describe(self):
        out = []
        for i, (kind, ident) in enumerate(zip(self.kinds, self.ids)):
            s = SHAPES[kind]
            out.append({"id": ident, "kind": kind, "shape": s["shape"], "radius": round(s["radius"], 4),
                        "half_len": round(s["half_len"], 4), "half": [round(v, 4) for v in s["half"]],
                        "pos": [round(float(v), 5) for v in self.pos[i]],
                        "rot": [round(float(v), 5) for v in self.rot[i].reshape(9)],
                        "sub": round(float(self.submerged[i]), 3)})
        return out
