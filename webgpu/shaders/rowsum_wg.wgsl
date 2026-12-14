// rowsum16 through workgroup memory (no subgroups): sum of v over the 16 invocations t & ~15 .. (t & ~15) + 15.
// Must be called in uniform control flow by all 128 invocations of a GNN tile workgroup.
var<workgroup> rs_buf: array<vec4f, 128>;

fn rowsum16(v: vec4f, t: u32) -> vec4f {
  rs_buf[t] = v;
  workgroupBarrier();
  let base = t & ~15u;
  var s = vec4f(0.0);
  for (var q = 0u; q < 16u; q++) { s += rs_buf[base + q]; }
  workgroupBarrier();
  return s;
}
