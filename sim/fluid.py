# Portions adapted from NeDO (https://github.com/zhojyu/nedo, commit 8124a20), Copyright the NeDO authors,
# licensed under the Apache License 2.0 (licenses/NeDO-Apache-2.0.txt). Modified for 2D particle fluids.
"""2D particle fluid written as an incremental potential (implicit Euler as minimization).

Per time step we minimize, over particle positions x:

    E(x) = sum_i 1/(2 dt^2) |x_i - x~_i|^2                    inertia (+ gravity, folded into x~)
         + k/2 sum_i max(C_i + lambda_i / k, 0)^2               one-sided incompressibility, augmented Lagrangian
         + nu/(2 dt) sum_ij w_ij |dx_i - dx_j|^2                viscosity (dx = x - x_start, w frozen at step start;
                                                                nu is a rate in 1/s, so it does not depend on dt)
         + kw/2 sum_i (wall penetration)^2                      soft walls

C_i = rho_i / rho0 + wall_fill_i - 1, with rho from the 2D Wendland C2 kernel (no pairing instability,
Dehnen & Aly 2012) and wall_fill the fraction of the kernel lying beyond each wall (so particles near
walls see the wall as fluid instead of reading low density). lambda_i is a per-particle pressure that
accumulates across time steps (lambda <- max(0, lambda + k C)). Off by default: Gemini's review showed this
cross-step update is an undamped integrator, unstable on low-frequency modes (see DEVLOG).

The per-iteration move truncation and the box clamp play the role of NeDO's Divide-and-Truncate.

Optional scenario terms (sim/scenarios.py; all off by default, and with them off every result is bit-identical):
- static or moving obstacles (Scene.obstacles: boxes and capsules as signed distance fields), with the same soft
  penalty and wall fill as the tank walls: E += kw/2 sum_i max(r - d_i, 0)^2, fill_i = 1 - (1 - tank)(1 - G(d_i)),
  and the same hard clamp: packed_clamp_box projects an accepted iterate inside a solid onto its surface;
- per-particle materials (Scene.block_materials, MATERIALS): the inertia (and so gravity) is weighted by the mass,
  m_i/(2 dt^2) |x_i - x~_i|^2, so a lighter fluid floats (buoyancy); a material may set its own viscosity (pair
  rate = mean of the two particles' rates); optional cross-material repulsion (Scene.immiscibility) penalizes
  unlike pairs closer than the kernel radius: E += k_im/2 sum_{unlike ij} w_ij^2 (w = Wendland shape, 1 at r = 0).
"""

from dataclasses import dataclass, field
import math

import torch

GRAVITY = 9.81
KERNEL_RADIUS = 2.6      # support radius h in particle spacings
SEARCH_MARGIN = 2.0      # neighbour-list margin in spacings (refresh when a particle drifts 0.5 spacing)
MAX_MOVE = 0.5           # max per-particle move per iteration, in spacings (2 x (0.5 + 0.5) <= margin)


def wendland(r2: torch.Tensor, h) -> torch.Tensor:
    """2D Wendland C2 kernel W(r) = 7/(pi h^2) (1 - q)^4 (1 + 4q), q = r/h, from squared distances."""
    q = (r2.clamp_min(0) + 1e-30).sqrt() / h
    t = (1 - q).clamp_min(0)
    return 7.0 / (math.pi * h * h) * t ** 4 * (1 + 4 * q)


def lattice_rest_density(spacing: float, h: float) -> float:
    """Density of an interior particle in a perfect square lattice (self term included)."""
    reach = int(math.ceil(h / spacing)) + 1
    coords = torch.arange(-reach, reach + 1, dtype=torch.float64) * spacing
    gx, gy = torch.meshgrid(coords, coords, indexing="ij")
    return float(wendland(gx.square() + gy.square(), h).sum())


def _wall_fill_polynomial(degree: int = 8) -> list[float]:
    """Fit G(q): the density a particle at distance q*h from a wall is missing, as a fraction of the lattice rest
    density, as a polynomial in u = 1 - q with G(u=0) = 0.

    Calibrated against the discrete square lattice (ghost rows at -(k + 1/2) spacings beyond the wall), not the
    continuous kernel integral: the continuous version left a still lattice 2.5% over-compressed on the first row
    (Astra review, DEVLOG). In spacing units h = KERNEL_RADIUS, so one fit serves every scene."""
    h = KERNEL_RADIUS
    reach = int(math.ceil(h)) + 2
    columns = torch.arange(-reach, reach + 1, dtype=torch.float64)
    ghost_rows = -(torch.arange(0, reach, dtype=torch.float64) + 0.5)
    gx, gy = torch.meshgrid(columns, ghost_rows, indexing="ij")
    rest = lattice_rest_density(1.0, h)
    q = torch.linspace(0, 1, 401, dtype=torch.float64)
    g = torch.stack([wendland(gx.square() + (gy - qi * h).square(), h).sum() for qi in q]) / rest
    u = 1 - q
    powers = torch.stack([u ** p for p in range(1, degree + 1)], 1)
    coeffs = torch.linalg.lstsq(powers, g[:, None]).solution.flatten()
    return coeffs.tolist()


WALL_FILL = _wall_fill_polynomial()


def wall_fill(distance: torch.Tensor, h) -> torch.Tensor:
    u = (1 - (distance / h).clamp(0, 1))
    result = torch.zeros_like(u)
    for power, c in enumerate(WALL_FILL, start=1):
        result = result + c * u ** power
    return result


# name, mass (density relative to water: inertia and gravity weight), viscosity rate (1/s) or None for the scene's
MATERIALS = (
    ("water", 1.0, None),
    ("oil", 0.8, None),
    ("honey", 1.4, 40.0),
)
OBSTACLE_KINDS = ("box", "capsule")   # ("box", cx, cy, half_w, half_h, angle) | ("capsule", x0, y0, x1, y1, radius)


def obstacle_rows(obstacles, t=0.0) -> torch.Tensor:
    """(M, 6) float32 rows [kind, a, b, c, d, e] of obstacle tuples at time t. An optional 7th item {"dx", "dy",
    "period", "phase"} moves the obstacle: (a, b) and, for capsules, (c, d) shift by (dx, dy) sin(2 pi t / period +
    phase)."""
    rows = []
    for o in obstacles:
        kind, values = OBSTACLE_KINDS.index(o[0]), [float(v) for v in o[1:6]]
        if len(o) > 6 and o[6]:
            m = o[6]
            s = math.sin(2 * math.pi * t / m["period"] + m.get("phase", 0.0))
            dx, dy = m.get("dx", 0.0) * s, m.get("dy", 0.0) * s
            values[0] += dx; values[1] += dy
            if kind == 1:
                values[2] += dx; values[3] += dy
        rows.append([float(kind)] + values)
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)


def obstacle_sdf_rows(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Signed distance (N, M) of points x (N, 2) to every obstacle row (M, 6)."""
    kind, a, b, c, d, e = (rows[:, k][None, :] for k in range(6))
    px, py = x[:, 0:1], x[:, 1:2]
    # box: centre (a, b), half extents (c, d), angle e
    ce, se = torch.cos(e), torch.sin(e)
    lx, ly = ce * (px - a) + se * (py - b), -se * (px - a) + ce * (py - b)
    qx, qy = lx.abs() - c, ly.abs() - d
    outside = (qx.clamp_min(0).square() + qy.clamp_min(0).square() + 1e-30).sqrt()
    inside = torch.maximum(qx, qy)
    box = torch.where(inside > 0, outside, inside)   # on a face (d = 0, where the clamp projects) the face normal
    # capsule: segment (a, b) -> (c, d), radius e
    bx, by = c - a, d - b
    ax, ay = px - a, py - b
    h = ((ax * bx + ay * by) / (bx * bx + by * by).clamp_min(1e-30)).clamp(0, 1)
    capsule = ((ax - bx * h).square() + (ay - by * h).square() + 1e-30).sqrt() - e
    return torch.where(kind == 0, box, capsule)


@dataclass
class Scene:
    """One fluid episode: tank, fluid blocks and material, in metres and seconds.

    blocks: (x0, y0, width, height, vx, vy) rectangles of fluid on the square lattice."""

    tank_width: float = 1.6
    blocks: list = field(default_factory=lambda: [(0.0, 0.0, 0.4, 0.8, 0.0, 0.0)])
    spacing: float = 0.0133
    dt: float = 1.0 / 200.0
    stiffness_ratio: float = 3.0e3     # density Hessian / inertia Hessian
    wall_ratio: float = 1.0e3
    viscosity: float = 0.0             # nu: relative-velocity damping rate (1/s)
    augmented: bool = False            # accumulate per-particle pressure across steps (unstable, see DEVLOG)
    jitter: float = 0.0
    obstacles: tuple = ()              # solid shapes (obstacle_rows); fluid lattice sites inside them are dropped
    block_materials: tuple = ()        # MATERIALS index per block (default water); () = single material, no mass term
    immiscibility: float = 0.0         # cross-material repulsion k_im as a multiple of the density stiffness k

    @property
    def h(self) -> float:
        return KERNEL_RADIUS * self.spacing

    @property
    def search_radius(self) -> float:
        return self.h + SEARCH_MARGIN * self.spacing

    def initial_state(self, generator=None) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.spacing
        positions, velocities = [], []
        for x0, y0, w, h, vx, vy in self.blocks:
            nx, ny = max(1, int(round(w / s))), max(1, int(round(h / s)))
            xs = x0 + (torch.arange(nx, dtype=torch.float32) + 0.5) * s
            ys = y0 + (torch.arange(ny, dtype=torch.float32) + 0.5) * s
            gx, gy = torch.meshgrid(xs, ys, indexing="ij")
            p = torch.stack((gx.flatten(), gy.flatten()), dim=1)
            positions.append(p)
            velocities.append(torch.tensor([vx, vy], dtype=torch.float32).expand_as(p))
        x = torch.cat(positions)
        v = torch.cat(velocities).clone()
        keep = self._outside_obstacles(x)
        if self.jitter > 0:
            x = x + (torch.rand(x.shape, generator=generator) - 0.5) * 2 * self.jitter * s
        x[:, 0] = x[:, 0].clamp(0.5 * s, self.tank_width - 0.5 * s)
        if keep is not None:
            x, v = x[keep], v[keep]
        return x, v

    def _outside_obstacles(self, lattice):
        """Mask of lattice sites at least one spacing clear of every obstacle (None without obstacles)."""
        if not self.obstacles:
            return None
        return obstacle_sdf_rows(lattice, obstacle_rows(self.obstacles)).min(1).values > self.spacing

    def particle_materials(self) -> torch.Tensor | None:
        """MATERIALS index per particle in initial_state order, or None for a single-material scene."""
        if not self.block_materials:
            return None
        s, ids, sites = self.spacing, [], []
        for (x0, y0, w, h, _, _), m in zip(self.blocks, self.block_materials):
            nx, ny = max(1, int(round(w / s))), max(1, int(round(h / s)))
            xs = x0 + (torch.arange(nx, dtype=torch.float32) + 0.5) * s
            ys = y0 + (torch.arange(ny, dtype=torch.float32) + 0.5) * s
            gx, gy = torch.meshgrid(xs, ys, indexing="ij")
            sites.append(torch.stack((gx.flatten(), gy.flatten()), dim=1))
            ids.append(torch.full((nx * ny,), int(m), dtype=torch.int64))
        material = torch.cat(ids)
        keep = self._outside_obstacles(torch.cat(sites))
        return material if keep is None else material[keep]


@dataclass
class Params:
    """Per-episode constants."""

    dt: float
    h: float
    spacing: float
    rho0: float
    k: float
    kw: float
    viscosity: float
    tank_width: float
    search_radius: float
    obstacles: torch.Tensor | None = None   # (M, 6) obstacle_rows at t = 0 (moving ones: set NodeFields.obstacles)
    material: torch.Tensor | None = None    # (N,) MATERIALS index per particle
    immiscibility: float = 0.0

    @classmethod
    def from_scene(cls, scene: Scene, stiffness_scale: float = 1.0) -> "Params":
        dt, s = scene.dt, scene.spacing
        rho0 = lattice_rest_density(s, scene.h)
        k = stiffness_scale * scene.stiffness_ratio * s * s / (dt * dt)
        kw = scene.wall_ratio / (dt * dt)
        return cls(dt, scene.h, s, rho0, k, kw, scene.viscosity, scene.tank_width, scene.search_radius,
                   obstacle_rows(scene.obstacles) if scene.obstacles else None, scene.particle_materials(),
                   scene.immiscibility)


@dataclass
class NodeFields:
    """Per-node copies of episode constants, so many episodes can share one energy evaluation."""

    segment: torch.Tensor   # (N,) episode index
    count: int              # number of episodes
    dt: torch.Tensor
    h: torch.Tensor
    spacing: torch.Tensor
    rho0: torch.Tensor
    k: torch.Tensor
    kw: torch.Tensor
    viscosity: torch.Tensor
    tank_width: torch.Tensor
    # optional scenario terms (None: off)
    obstacles: torch.Tensor | None = None   # (M, 7) obstacle rows + episode index
    mass: torch.Tensor | None = None        # (N,) per-particle mass
    material: torch.Tensor | None = None    # (N,) material id (immiscibility)
    immiscibility: torch.Tensor | None = None   # (N,) k_im per node

    @classmethod
    def build(cls, params: list[Params], sizes: list[int], device) -> "NodeFields":
        lengths = torch.tensor(sizes, device=device)
        segment = torch.repeat_interleave(torch.arange(len(sizes), device=device), lengths, output_size=sum(sizes))

        def per_node(name):
            return torch.tensor([getattr(p, name) for p in params], device=device)[segment]

        names = ("dt", "h", "spacing", "rho0", "k", "kw", "viscosity", "tank_width")
        fields = cls(segment, len(sizes), *(per_node(n) for n in names))
        if any(p.obstacles is not None for p in params):
            fields.obstacles = torch.cat([torch.cat((p.obstacles, torch.full((len(p.obstacles), 1), float(b))), 1)
                                          for b, p in enumerate(params) if p.obstacles is not None]).to(device)
        if any(p.material is not None for p in params):
            material = torch.cat([p.material if p.material is not None else torch.zeros(n, dtype=torch.int64)
                                  for p, n in zip(params, sizes)]).to(device)
            fields.material = material
            fields.mass = torch.tensor([m[1] for m in MATERIALS], device=device)[material]
            own = torch.tensor([float("nan") if m[2] is None else m[2] for m in MATERIALS], device=device)[material]
            fields.viscosity = torch.where(torch.isnan(own), fields.viscosity, own)
            if any(p.immiscibility for p in params):
                fields.immiscibility = per_node("immiscibility") * fields.k
        return fields

    def set_obstacles(self, rows: torch.Tensor):
        """Replace a single episode's obstacle rows (M, 6), e.g. a moving paddle at the end of the next step."""
        self.obstacles = torch.cat((rows, rows.new_zeros(len(rows), 1)), 1).to(self.segment.device)


def obstacle_distance(x, f: NodeFields) -> torch.Tensor:
    """(N,) signed distance of each node to the nearest obstacle of its own episode."""
    d = obstacle_sdf_rows(x, f.obstacles[:, :6])
    other = f.obstacles[:, 6][None, :] != f.segment[:, None].to(f.obstacles.dtype)
    return d.masked_fill(other, float("inf")).min(1).values


@dataclass
class StepData:
    """What the energy needs besides the iterate: per node (N,...) and per pair (P,...)."""

    inertial: torch.Tensor     # x~
    start: torch.Tensor        # positions at the start of the step
    pressure: torch.Tensor     # augmented-Lagrangian lambda
    pairs: torch.Tensor        # (P, 2) neighbour list, i < j
    pair_weight: torch.Tensor  # viscosity weights W(r_start)/W(0)


def walls_fill(x, f: NodeFields) -> torch.Tensor:
    """Kernel fraction beyond the walls; inclusion-exclusion so the floor corners are not counted twice."""
    sides = wall_fill(x[:, 0], f.h) + wall_fill(f.tank_width - x[:, 0], f.h)
    floor = wall_fill(x[:, 1], f.h)
    tank = sides + floor - sides * floor
    if f.obstacles is None:
        return tank
    solid = wall_fill(obstacle_distance(x, f), f.h)
    return tank + solid - tank * solid


def compression(x, pairs, f: NodeFields) -> torch.Tensor:
    i, j = pairs[:, 0], pairs[:, 1]
    w = wendland((x[i] - x[j]).square().sum(-1), f.h[i])
    rho = wendland(torch.zeros_like(f.h), f.h).index_add(0, i, w).index_add(0, j, w)
    return rho / f.rho0 + walls_fill(x, f) - 1.0


def walls_fill_gradient(x, f: NodeFields) -> torch.Tensor:
    """d(walls_fill_i)/d(x_i): each particle's own wall-fill gradient (wall fill depends only on x_i)."""
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(walls_fill(xg, f).sum(), xg)
    return g


def packed_energy(x, step: StepData, f: NodeFields) -> torch.Tensor:
    """Energy of every episode (B,), for episodes concatenated along the node axis."""
    c = compression(x, step.pairs, f)
    density = 0.5 * f.k * (c + step.pressure / f.k).clamp_min(0).square()
    r = 0.5 * f.spacing
    walls = ((r - x[:, 0]).clamp_min(0).square() + (r - (f.tank_width - x[:, 0])).clamp_min(0).square()
             + (r - x[:, 1]).clamp_min(0).square())
    if f.obstacles is not None:
        walls = walls + (r - obstacle_distance(x, f)).clamp_min(0).square()
    inertia = (x - step.inertial).square().sum(-1)
    if f.mass is not None:
        inertia = f.mass * inertia
    per_node = 0.5 / f.dt.square() * inertia + density + 0.5 * f.kw * walls
    i, j = step.pairs[:, 0], step.pairs[:, 1]
    d = x - step.start
    shear = step.pair_weight * (d[i] - d[j]).square().sum(-1)
    rate = f.viscosity / f.dt
    pair_rate = rate[i] if f.mass is None else 0.5 * (rate[i] + rate[j])
    per_pair_visc = 0.5 * pair_rate * shear
    if f.immiscibility is not None:
        unlike = (f.material[i] != f.material[j]).to(x.dtype)
        shape = wendland((x[i] - x[j]).square().sum(-1), f.h[i]) / wendland(torch.zeros_like(f.h[i]), f.h[i])
        per_pair_visc = per_pair_visc + 0.5 * f.immiscibility[i] * unlike * shape.square()
    per_node = per_node.index_add(0, i, per_pair_visc)
    return per_node.new_zeros(f.count).index_add(0, f.segment, per_node)


def packed_clamp_box(x, f: NodeFields) -> torch.Tensor:
    clamped = torch.stack((torch.minimum(x[:, 0].clamp_min(0), f.tank_width), x[:, 1].clamp_min(0)), dim=1)
    if f.obstacles is None:
        return clamped
    # obstacles get the box clamp's role too: a particle inside a solid is projected onto its surface (d = 0)
    with torch.enable_grad():
        xg = clamped.detach().requires_grad_(True)
        d = obstacle_distance(xg, f)
        (normal,) = torch.autograd.grad(d.sum(), xg)
    out = clamped - d.detach().clamp_max(0)[:, None] * normal
    return torch.stack((torch.minimum(out[:, 0].clamp_min(0), f.tank_width), out[:, 1].clamp_min(0)), dim=1)


def truncate_moves(update: torch.Tensor, f: NodeFields) -> torch.Tensor:
    """Smoothly saturate each particle's move at MAX_MOVE spacings: length -> limit * tanh(length / limit).
    Keeps the neighbour list valid and, unlike a hard projection, keeps a gradient in the radial direction."""
    limit = MAX_MOVE * f.spacing
    length = update.norm(dim=1).clamp_min(1e-30)
    return update * (limit * torch.tanh(length / limit) / length)[:, None]


def build_pairs(x: torch.Tensor, radius: float) -> torch.Tensor:
    """All unordered pairs (i < j) closer than radius. Dense distances: fine for a few thousand particles."""
    d2 = torch.cdist(x, x).square()
    mask = torch.triu(d2 < radius * radius, diagonal=1)
    return mask.nonzero().to(torch.int64)


def pair_weights(start: torch.Tensor, pairs: torch.Tensor, h: float) -> torch.Tensor:
    d2 = (start[pairs[:, 0]] - start[pairs[:, 1]]).square().sum(-1)
    return wendland(d2, h) / wendland(torch.zeros((), device=start.device), h)


def inertial_target(x: torch.Tensor, v: torch.Tensor, p: Params) -> torch.Tensor:
    return x + p.dt * v + p.dt * p.dt * x.new_tensor([0.0, -GRAVITY])


def initial_guess(x, v, previous_v, p: Params) -> torch.Tensor:
    """NeDO's 'adaptive' initialization: apply gravity only as far as the velocity actually changed,
    so a resting pool is not pushed into the floor at the start of every step."""
    dy = ((previous_v[:, 1] - v[:, 1]) * p.dt).clamp(0, GRAVITY * p.dt * p.dt)
    guess = x + p.dt * v
    return torch.stack((guess[:, 0], guess[:, 1] - dy), 1)


def gauss_newton_diagonal(x, step: StepData, f: NodeFields) -> torch.Tensor:
    """Per-particle, per-axis Gauss-Newton Hessian diagonal (Jacobi preconditioner)."""
    i, j = step.pairs[:, 0], step.pairs[:, 1]
    c = compression(x, step.pairs, f)
    active = ((c + step.pressure / f.k) > 0).to(x.dtype)
    with torch.enable_grad():
        d = (x[i] - x[j]).detach().requires_grad_(True)
        w = wendland(d.square().sum(-1), f.h[i])
        (grad_w,) = torch.autograd.grad(w.sum(), d)          # dW/d(x_i - x_j) per pair
    grad_w = grad_w / f.rho0[i, None]
    own = torch.zeros_like(x).index_add(0, i, grad_w).index_add(0, j, -grad_w) + walls_fill_gradient(x, f)
    cross = torch.zeros_like(x)
    cross = cross.index_add(0, i, active[j, None] * grad_w.square())
    cross = cross.index_add(0, j, active[i, None] * grad_w.square())
    density_diag = f.k[:, None] * (active[:, None] * own.square() + cross)
    visc = torch.zeros_like(f.k).index_add(0, i, step.pair_weight).index_add(0, j, step.pair_weight)
    visc_diag = (f.viscosity / f.dt * visc)[:, None]
    r = 0.5 * f.spacing
    walls = torch.stack((
        ((x[:, 0] < r) | (x[:, 0] > f.tank_width - r)).to(x.dtype),
        (x[:, 1] < r).to(x.dtype),
    ), dim=1) * f.kw[:, None]
    inertia = (1.0 / f.dt.square())[:, None]
    if f.mass is not None:
        inertia = inertia * f.mass[:, None]
    if f.obstacles is not None:   # penalty curvature along the (unknown) normal: bound it on both axes
        walls = walls + (obstacle_distance(x, f) < r).to(x.dtype)[:, None] * f.kw[:, None]
    return inertia + density_diag + visc_diag + walls
