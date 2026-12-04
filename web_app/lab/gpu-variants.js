// Shader rewrites under test: 16-bit maths and fusing the first two layers.
export const toF16 = (code) => 'enable f16;\n' + code
  .replace(/vec4f\(/g, 'vec4h(').replace(/mat4x4f/g, 'mat4x4h')
  .replace(/textureLoad\(src, q, (\d+), 0\)/g, 'vec4h(textureLoad(src, q, $1, 0))')
  .replace(/textureStore\(dst, p, (\d+), (.*)\);/g, 'textureStore(dst, p, $1, vec4f($2));')

// Layer fusion: run conv 1 and the 1x1 conv after it in one shader, so the 56
// intermediate channels stay in registers and never reach memory.
export function fusedWGSL(a, b) {
  const num = (v) => { const t = Number(v).toPrecision(7); return /[.e]/.test(t) ? t : `${t}.0` }
  const vec = (f) => `vec4f(${[0, 1, 2, 3].map((j) => num(f(j))).join(', ')})`
  const mat = (f) => `mat4x4f(${[0, 1, 2, 3].map((c) => vec((j) => f(j, c))).join(', ')})`
  const mid = Math.ceil(a.cout / 4), nout = Math.ceil(b.cout / 4), r = (a.k - 1) / 2
  const wa = (o, i, y, x) => (o < a.cout && i < a.cin ? a.w[((o * a.cin + i) * a.k + y) * a.k + x] : 0)
  const wb = (o, i) => (o < b.cout && i < b.cin ? b.w[o * b.cin + i] : 0)
  let body = ''
  for (let o = 0; o < mid; o++) body += `  var a${o} = ${vec((j) => a.b[o * 4 + j] ?? 0)};\n`
  for (let y = 0; y < a.k; y++) for (let x = 0; x < a.k; x++) {
    body += `  {\n    let q = clamp(p + vec2i(${x - r}, ${y - r}), vec2i(0), hi);\n    let v0 = textureLoad(src, q, 0, 0);\n`
    for (let o = 0; o < mid; o++) body += `    a${o} += ${mat((j, c) => wa(o * 4 + j, c, y, x))} * v0;\n`
    body += '  }\n'
  }
  for (let o = 0; o < mid; o++) body += `  a${o} = max(a${o}, vec4f(0.0));\n`
  for (let o = 0; o < nout; o++) {
    body += `  var o${o} = ${vec((j) => b.b[o * 4 + j] ?? 0)};\n`
    for (let i = 0; i < mid; i++) body += `  o${o} += ${mat((j, c) => wb(o * 4 + j, i * 4 + c))} * a${i};\n`
    body += `  textureStore(dst, p, ${o}, max(o${o}, vec4f(0.0)));\n`
  }
  return `@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(src));
  let p = vec2i(id.xy);
  if (p.x >= size.x || p.y >= size.y) { return; }
  let hi = size - 1;
${body}}`
}
