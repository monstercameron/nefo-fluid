# Portions adapted from NeDO (https://github.com/zhojyu/nedo, commit 8124a20), Copyright the NeDO authors,
# licensed under the Apache License 2.0 (licenses/NeDO-Apache-2.0.txt). Modified for 2D particle fluids.
"""NeDO's learned optimizer, ported to 2D particle graphs.

Same design as nedo/nn/network.py: per-node features are the current gradient, the previous
gradient and the previous update (3 x D numbers, scale-normalized and soft-clipped); one
mean-aggregation message-passing block; a per-node direction head and a per-episode, per-axis
log step-size controller. The network never sees positions, densities or material constants
(unless --force-features: then it also sees every force term as a dimensionless step in spacings, the local
conditioning, its compression, boundary distance and move, and every coarse cell's force balance).
Several episodes are packed into one graph; `segment` maps every node to its episode.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn

MIN_LOG_SCALE = -20.0
DIM = 2


def soft_clip(value):
    return 10.0 * torch.tanh(value / 10.0)


def segment_max(values, segment, count):
    out = values.new_zeros(count)
    return out.scatter_reduce(0, segment, values, "amax", include_self=False)


def segment_sum(values, segment, count):
    return values.new_zeros((count,) + values.shape[1:]).index_add(0, segment, values)


@dataclass
class History:
    last_gradient: torch.Tensor   # (n, D)
    last_update: torch.Tensor     # (n, D)
    log_scale: torch.Tensor       # (D,)

    @classmethod
    def initial(cls, n, device, initial_scale):
        zeros = torch.zeros(n, DIM, device=device)
        return cls(zeros, zeros.clone(), torch.full((DIM,), math.log(initial_scale), device=device))

    def detach(self):
        return History(self.last_gradient.detach(), self.last_update.detach(), self.log_scale.detach())


@dataclass
class Graph:
    """Directed edges src -> dst (self loops included) with optional weights; averages over in-edges."""

    src: torch.Tensor
    dst: torch.Tensor
    weight: torch.Tensor | None
    norm: torch.Tensor          # (nodes,) sum of in-edge weights (or degree)

    @classmethod
    def build(cls, src, dst, nodes, weight=None):
        w = torch.ones_like(src, dtype=torch.float32) if weight is None else weight
        norm = torch.zeros(nodes, device=src.device).index_add(0, dst, w).clamp_min(1e-12)
        return cls(src, dst, weight, norm)

    def mean(self, values):
        gathered = values[self.src] if self.weight is None else values[self.src] * self.weight[:, None]
        return values.new_zeros(values.shape).index_add(0, self.dst, gathered) / self.norm[:, None]


@dataclass
class Level:
    """A coarse level: nodes pooled into grid cells, cells connected to their 8 neighbours."""

    cluster: torch.Tensor       # (N,) cluster id per node
    count: int
    size: torch.Tensor          # (C,) nodes per cluster
    graph: Graph

    @classmethod
    def build(cls, positions, segment, cell):
        base = 1 << 12
        cx = torch.div(positions[:, 0], cell, rounding_mode="floor").long().clamp(0, base - 3) + 1
        cy = torch.div(positions[:, 1], cell, rounding_mode="floor").long().clamp(0, base - 3) + 1
        keys = (segment * base + cx) * base + cy
        unique, cluster = torch.unique(keys, return_inverse=True)
        count = len(unique)
        size = torch.bincount(cluster, minlength=count).float()
        ux, uy = (unique // base) % base, unique % base
        useg = unique // (base * base)
        src, dst = [], []
        ids = torch.arange(count, device=positions.device)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                target = (useg * base + ux + ox) * base + uy + oy
                where = torch.searchsorted(unique, target).clamp(max=count - 1)
                found = unique[where] == target
                src.append(where[found])
                dst.append(ids[found])
        return cls(cluster, count, size, Graph.build(torch.cat(src), torch.cat(dst), count))

    def pool(self, values):
        return values.new_zeros(self.count, values.shape[1]).index_add(0, self.cluster, values) / self.size[:, None]


@dataclass
class Packed:
    """Several episodes concatenated into one graph, plus optional coarse levels."""

    segment: torch.Tensor      # (N,) episode index per node
    lengths: torch.Tensor      # (B,)
    graph: Graph
    levels: list

    @classmethod
    def build(cls, sizes, pair_lists, device, *, positions=None, h=None, spacing=None,
              weighted=False, level_factors=()):
        lengths = torch.tensor(sizes, device=device)
        segment = torch.repeat_interleave(torch.arange(len(sizes), device=device), lengths, output_size=sum(sizes))
        offsets = [0]
        for n in sizes[:-1]:
            offsets.append(offsets[-1] + n)
        total = sum(sizes)
        pairs = torch.cat([p + o for p, o in zip(pair_lists, offsets)])
        # Message passing uses true neighbours only (r < h), not the padded neighbour list.
        r2 = (positions[pairs[:, 0]] - positions[pairs[:, 1]]).square().sum(-1)
        pairs = pairs[r2 < h[pairs[:, 0]].square()]
        loops = torch.arange(total, device=device)
        src = torch.cat((pairs[:, 0], pairs[:, 1], loops))
        dst = torch.cat((pairs[:, 1], pairs[:, 0], loops))
        weight = None
        if weighted:
            # Wendland kernel shape W(r)/W(0) in [0, 1]: closer neighbours count more.
            q = ((positions[src] - positions[dst]).square().sum(-1) + 1e-30).sqrt() / h[dst]
            weight = (1 - q).clamp_min(0) ** 4 * (1 + 4 * q)
        levels = [Level.build(positions, segment, factor * spacing) for factor in level_factors]
        return cls(segment, lengths, Graph.build(src, dst, total, weight), levels)


class ScaleSegments(torch.autograd.Function):
    """Identity forward; backward multiplies each episode's gradient by its weight. Applied before
    NormalizeSegments in the forward pass, so its backward runs after the normalization: a per-episode training
    weight that the normalization cannot cancel (used for the terminal-iteration weight)."""

    @staticmethod
    def forward(ctx, value, segment, weight):
        ctx.save_for_backward(segment, weight)
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        segment, weight = ctx.saved_tensors
        return gradient * weight[segment][:, None], None, None


class NormalizeSegments(torch.autograd.Function):
    """Identity forward; backward rescales each episode's incoming gradient to unit norm.

    This makes every episode contribute equally whatever the size of its energy, so the loss
    needs no hand-tuned weighting (NeDO's NormalizeBackward)."""

    @staticmethod
    def forward(ctx, value, segment, count):
        ctx.save_for_backward(segment)
        ctx.count = count
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        (segment,) = ctx.saved_tensors
        flat = gradient.reshape(gradient.shape[0], -1)
        peak = segment_max(flat.abs().amax(-1), segment, ctx.count)
        scaled = flat / torch.where(peak > 0, peak, 1.0)[segment, None]
        norm = segment_sum(scaled.square().sum(-1), segment, ctx.count).sqrt()
        scaled = scaled / torch.where(norm > 0, norm, 1.0)[segment, None]
        return scaled.reshape_as(gradient), None, None


def preconditioned_features(step, history_step, history_update, spacing):
    """Fixed-point features (--preconditioned, Gemini round 5): the local Newton step p = -g/D, the previous one and
    the previous update, all in particle spacings (an absolute scale: a settled pool no longer looks like a dam
    break), plus log10 |p| / 6. 7 numbers per node."""
    s = spacing[:, None]
    magnitude = (step.norm(dim=-1, keepdim=True) / s + 1e-6).log10() / 6.0
    return torch.cat((soft_clip(step / s), soft_clip(history_step / s), soft_clip(history_update / s), magnitude), -1)


def features(gradient, history_gradient, history_update, log_scale, packed: Packed, pinned=None):
    """Scale-free node features: [g / rms(g), g_prev / rms(g), dx_prev / step_scale]."""
    count = len(packed.lengths)
    tiny = torch.finfo(gradient.dtype).tiny
    seg = packed.segment
    peak = segment_max(gradient.abs().amax(-1), seg, count)
    scaled = gradient / torch.where(peak > 0, peak, 1.0)[seg, None]
    mean_square = segment_sum(scaled.square().sum(-1), seg, count) / (packed.lengths * DIM).clamp_min(1)
    rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[seg, None]
    update_scale = log_scale.exp().clamp_min(tiny)[seg]
    return torch.cat((
        soft_clip(gradient / rms),
        soft_clip(history_gradient / rms),
        soft_clip(history_update / update_scale),
    ), dim=-1)


FORCE_TERMS = ("inertia", "density", "walls", "viscosity", "interface")
STEP_UNIT = 1e-3          # --force-features displacements: asinh(value / 1e-3 spacings)
COMPRESSION_UNIT = 0.01   # --force-features compression-like scalars: asinh(value / 0.01)
# per node, "basic": u_t (5 x D), asinh C, C > 0, wall-aware fullness, boundary distance, normal (D), move (D),
# pressure gradient (D), divergence; "full" adds q_t (5 x D), log10 conditioning, 4 diagonal shares, 4 dimensionless
# groups and the density rate
NODE_FORCE_FEATURES = {"basic": 2 * len(FORCE_TERMS) + 2 + 1 + 1 + 3 * DIM + 1,      # = 21
                       "full": 4 * len(FORCE_TERMS) + 2 + 1 + 1 + 3 * DIM + 1 + 1 + 4 + 4 + 1}   # = 41
CELL_FORCE_FEATURES = DIM * (len(FORCE_TERMS) + 1) + 1   # pooled u_t, u_total, C+


def force_feature_count(levels, feature_set="full"):
    """Extra node inputs with --force-features: NODE_FORCE_FEATURES plus the node's cell u_total at every level."""
    return NODE_FORCE_FEATURES[feature_set] + DIM * levels


def force_features(node, cell, packed: Packed):
    """--force-features (owner 2026-12-14, "the solver can see all the forces"; units per Gemini round 7).

    Every force term g_t is a dimensionless displacement in particle spacings, so the inputs mean the same thing
    at any k, dt and resolution, and stay absolute (a settled pool reads ~0, a dam break ~0.1-1):
      q_t = -g_t / (D s)          the local Newton step of the term (D: the Gauss-Newton diagonal)
      u_t = -g_t dt^2 / (m s)     the free-flight step of the term (gravity reads g dt^2 / s ~ 0.2-0.5)
    both as asinh(value / STEP_UNIT). "basic" set: u_t, asinh(C / 0.01) and C > 0, neighbours / full + wall fill
    (< 1 only at a free surface), the boundary distance in spacings and its normal, this step's move in spacings, and
    two kernel-gradient channels (the C+ gradient and the divergence of the move), asinh(value / 0.01). "full" adds
    the compliance (q_t, log10(D dt^2 / m) and the diagonal shares D_t / D: why a node is stiff), the dimensionless
    groups log10 of G = g dt^2/s, R = k dt^2/s^2, R_w = k_w dt^2 and nu dt sum_j w_ij / m, and the density rate.
    node: (N, NODE_FORCE_FEATURES[set]), already scaled (solver.force_inputs); cell: (N, CELL_FORCE_FEATURES) linear
    quantities (u_t, u_total, C+) pooled into every coarse cell before the asinh, so equal and opposite interior
    pair forces cancel and the cell sees its net force balance. Returns the node inputs (N, force_feature_count)
    and, per coarse level, the cell inputs (C, CELL_FORCE_FEATURES)."""
    parts, cells = [node], []
    for level in packed.levels:
        pooled = level.pool(cell)
        cells.append(torch.cat((torch.asinh(pooled[:, :-1] / STEP_UNIT),
                                torch.asinh(pooled[:, -1:] / COMPRESSION_UNIT)), -1))
        parts.append(cells[-1][:, -1 - DIM:-1][level.cluster])
    return torch.cat(parts, -1), cells


class MeanGraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, graph: Graph):
        x = x + self.projection(graph.mean(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


class CoarseLevel(nn.Module):
    """Pool node features into cells, pass messages between cells, add the result back to the nodes."""

    def __init__(self, width, rounds, extra_inputs=0):
        super().__init__()
        # --force-features: the cell's pooled forces, encoded and added to the pooled hidden state
        self.force_in = nn.Linear(extra_inputs, width) if extra_inputs else None
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(rounds))
        self.back = nn.Linear(width, width)
        nn.init.zeros_(self.back.weight)
        nn.init.zeros_(self.back.bias)

    def forward(self, x, level: Level, extra=None):
        coarse = level.pool(x)
        if self.force_in is not None:
            coarse = coarse + self.force_in(extra)
        for block in self.blocks:
            coarse = block(coarse, level.graph)
        return x + self.back(coarse)[level.cluster]


PRECONDITIONED_BIAS = -4.0   # sigmoid(-4) = 0.018: the preconditioned head starts as Jacobi with relaxation ~0.13


def residual_gate(update, step, c, graph: Graph | None, eps):
    """Astra's residual gate: dx = u c|q| / sqrt(|u|^2 + c^2 |q|^2 + eps^2), q = D^-1 g (here `step`, detached).
    |dx| <= c|q|, dx ~ u when |u| << c|q|, and dx -> 0 as the residual -> 0: a fixed point at zero residual.
    With a graph, |q| is replaced by the neighbourhood RMS sqrt(mean_j |q_j|^2) (keeps non-local corrections alive
    at locally quiet nodes)."""
    q2 = step.square().sum(-1, keepdim=True)
    if graph is not None:
        q2 = graph.mean(q2)
    cq = c * q2.sqrt()
    return update * cq / (update.square().sum(-1, keepdim=True) + cq.square() + eps.square()[:, None]).sqrt()


class LearnedOptimizer(nn.Module):
    def __init__(self, width=96, depth=1, initial_scale=1e-4, weighted=False, level_factors=(), coarse_rounds=2,
                 reset_history=False, residual_gate=0.0, gate_neighborhood=False, preconditioned=False,
                 force_features=False):
        super().__init__()
        self.config = {"width": width, "depth": depth, "initial_scale": initial_scale, "weighted": weighted,
                       "level_factors": list(level_factors), "coarse_rounds": coarse_rounds}
        # Round-5 options; written to the config only when on, so older readers see an unchanged config.
        for key, value in (("reset_history", reset_history), ("residual_gate", residual_gate),
                           ("gate_neighborhood", gate_neighborhood), ("preconditioned", preconditioned),
                           ("force_features", "full" if force_features is True else force_features)):
            if value:
                self.config[key] = value
        self.initial_scale = initial_scale
        self.weighted = weighted
        # Inference-time switches (energy_bench overrides them; checkpoints set them through the config):
        self.reset_history = bool(reset_history)      # zero last gradient/update at the first iteration of a step
        self.residual_gate = float(residual_gate)     # 0 = off; else the gate constant c
        self.gate_neighborhood = bool(gate_neighborhood)
        self.preconditioned = bool(preconditioned)
        # --force-features set: "" (off), "basic" or "full" (True, from the first version, means "full")
        self.force_features = "full" if force_features is True else (force_features or "")
        self.normalize = True        # NormalizeSegments on the outputs (off with train.py --norm-floor)
        self.bf16 = False            # BF16 autocast of this module only (train.py --bf16); inputs and outputs fp32
        self.segment_weight = None   # training only: per-episode gradient weights (B,), see ScaleSegments
        self.level_factors = tuple(level_factors)
        cell_inputs = CELL_FORCE_FEATURES if force_features else 0
        self.levels = nn.ModuleList(CoarseLevel(width, coarse_rounds, cell_inputs) for _ in level_factors)
        # V-cycle post-smoothing: one fine block after the coarse corrections are added back.
        self.post = MeanGraphBlock(width) if level_factors else None
        inputs = 3 * DIM + 1 if preconditioned else 3 * DIM
        if force_features:
            inputs += force_feature_count(len(level_factors), self.force_features)
        self.input_encoder = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, DIM))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        if preconditioned:
            # per-node relaxation factor 0.1 + 1.9 sigmoid(a) on the local Newton step; no global step scale
            self.relax_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, DIM))
            nn.init.zeros_(self.relax_head[-1].weight)
            nn.init.constant_(self.relax_head[-1].bias, PRECONDITIONED_BIAS)
        else:
            self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, DIM))
            nn.init.zeros_(self.scale_head[-1].weight)
            nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))   # controller starts at exactly 0

    def output_layers(self):
        """Zero-initialized output layers (train.build_optimizers keeps them on AdamW)."""
        head = self.relax_head if self.preconditioned else self.scale_head
        return [self.direction_head[-1], head[-1]] + [level.back for level in self.levels]

    def _segments(self, value, segment, count):
        if self.segment_weight is not None:
            value = ScaleSegments.apply(value, segment, self.segment_weight)
        return NormalizeSegments.apply(value, segment, count) if self.normalize else value

    def forward(self, feats, previous_log_scale, packed: Packed, newton_step=None, spacing=None, cell_inputs=None):
        """Returns per-node updates (N, D) and the new per-episode log step scales (B, D).

        cell_inputs: with --force-features, one (C, CELL_FORCE_FEATURES) tensor per level (force_features).

        newton_step: q = D^-1 g per node (detached), needed by the residual gate and the preconditioned head
        (which moves along p = -q); spacing: per-node particle spacing (gate epsilon)."""
        count = len(packed.lengths)
        hidden = self.input_encoder(feats)
        for block in self.blocks:
            hidden = block(hidden, packed.graph)
        for index, (module, level) in enumerate(zip(self.levels, packed.levels)):
            hidden = module(hidden, level, None if cell_inputs is None else cell_inputs[index])
        if self.post is not None:
            hidden = self.post(hidden, packed.graph)
        hidden = self.output_norm(hidden)
        direction = self._segments(torch.tanh(self.direction_head(hidden)), packed.segment, count)
        if self.preconditioned:
            # Gemini's fixed-point head: dx = (0.1 + 1.9 sigmoid(a)) p + mean_nbr|p| tanh(dir), p = -D^-1 g.
            p = -newton_step
            relax = self._segments(0.1 + 1.9 * torch.sigmoid(self.relax_head(hidden)), packed.segment, count)
            reach = packed.graph.mean(p.norm(dim=-1, keepdim=True))
            update, log_scale = relax * p + reach * direction, previous_log_scale
        else:
            episodes = torch.arange(count, device=feats.device)
            pooled = segment_sum(hidden, packed.segment, count) / packed.lengths[:, None]
            controller = 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0      # in [-3, 1] per iteration
            controller = self._segments(controller, episodes, count)
            log_scale = (previous_log_scale + controller).clamp_min(MIN_LOG_SCALE)
            update = log_scale.exp()[packed.segment] * direction
        if self.residual_gate:
            graph = packed.graph if self.gate_neighborhood else None
            update = residual_gate(update, newton_step, self.residual_gate, graph, 1e-6 * spacing)
        return update, log_scale

    def needs_newton_step(self):
        return bool(self.residual_gate) or self.preconditioned
