// 8-thread row sum and 4-row-group sum through workgroup memory (fallback when subgroups are unavailable).
// Sized for up to 128 invocations per workgroup (k_post_pre uses 128; GNN tile kernels use 32).
var<workgroup> rs8_buf: array<vec4f, 128>;

fn rowsum8(v: vec4f, t: u32) -> vec4f {
  rs8_buf[t] = v;
  workgroupBarrier();
  let base = t & ~7u;
  var s = vec4f(0.0);
  for (var q = 0u; q < 8u; q++) { s += rs8_buf[base + q]; }
  workgroupBarrier();
  return s;
}

fn rgsum4(v: vec2f, t: u32) -> vec2f {
  rs8_buf[t] = vec4f(v, 0.0, 0.0);
  workgroupBarrier();
  let cg = t & 7u;
  let s = rs8_buf[cg].xy + rs8_buf[cg + 8u].xy + rs8_buf[cg + 16u].xy + rs8_buf[cg + 24u].xy;
  workgroupBarrier();
  return s;
}
