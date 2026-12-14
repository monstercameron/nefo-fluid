// rowsum16 with subgroups (requires subgroup size 32: a half-warp = the 16 invocations owning one row group)
fn rowsum16(v: vec4f, t: u32) -> vec4f {
  var s = v;
  s += subgroupShuffleXor(s, 1u);
  s += subgroupShuffleXor(s, 2u);
  s += subgroupShuffleXor(s, 4u);
  s += subgroupShuffleXor(s, 8u);
  return s;
}
