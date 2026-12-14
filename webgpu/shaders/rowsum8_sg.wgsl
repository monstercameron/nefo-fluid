// 8-thread row sum (cg = t & 7) and 4-row-group sum (rg = t >> 3) using subgroups (subgroup size 32).
fn rowsum8(v: vec4f, t: u32) -> vec4f {
  var s = v;
  s += subgroupShuffleXor(s, 1u);
  s += subgroupShuffleXor(s, 2u);
  s += subgroupShuffleXor(s, 4u);
  return s;
}

fn rgsum4(v: vec2f, t: u32) -> vec2f {
  var s = v;
  s += subgroupShuffleXor(s, 8u);
  s += subgroupShuffleXor(s, 16u);
  return s;
}
