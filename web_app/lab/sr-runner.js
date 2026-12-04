// Dependency-free WebGPU runner for the small SR chains in model_pipeline/mobile.
// Feature maps live in rgba16float 2D-array textures (4 channels per layer), so
// it needs neither the shader-f16 feature nor ONNX Runtime. Weights are baked
// into each shader as constants.

const f = (v) => {
  const s = Number(v).toPrecision(7)
  return /[.e]/.test(s) ? s : `${s}.0`
}

function convWGSL(layer, relu) {
  const { cin, cout, k, w, b } = layer
  const nin = Math.ceil(cin / 4), nout = Math.ceil(cout / 4), r = (k - 1) / 2
  const W = (o, i, y, x) => (o < cout && i < cin ? w[((o * cin + i) * k + y) * k + x] : 0)
  let body = ''
  for (let o = 0; o < nout; o++) {
    body += `  var o${o} = vec4f(${[0, 1, 2, 3].map((j) => f(b[o * 4 + j] ?? 0)).join(', ')});\n`
  }
  for (let y = 0; y < k; y++) {
    for (let x = 0; x < k; x++) {
      body += `  {\n    let q = clamp(p + vec2i(${x - r}, ${y - r}), vec2i(0), hi);\n`
      for (let i = 0; i < nin; i++) {
        body += `    let v${i} = textureLoad(src, q, ${i}, 0);\n`
        const scalar = cin - i * 4 === 1 // a lone channel: vector * scalar is enough
        for (let o = 0; o < nout; o++) {
          const col = (c) => `vec4f(${[0, 1, 2, 3].map((j) => f(W(o * 4 + j, i * 4 + c, y, x))).join(', ')})`
          body += scalar
            ? `    o${o} += ${col(0)} * v${i}.x;\n`
            : `    o${o} += mat4x4f(${[0, 1, 2, 3].map(col).join(', ')}) * v${i};\n`
        }
      }
      body += '  }\n'
    }
  }
  const store = Array.from({ length: nout }, (_, o) =>
    `  textureStore(dst, p, ${o}, ${relu ? `max(o${o}, vec4f(0.0))` : `o${o}`});`).join('\n')
  return `@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(src));
  let p = vec2i(id.xy);
  if (p.x >= size.x || p.y >= size.y) { return; }
  let hi = size - 1;
${body}${store}
}`
}

const inputWGSL = (source, luma) => `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var video: ${source};
@group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dst);
  if (id.x >= size.x || id.y >= size.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let c = ${source === 'texture_external'
    ? 'textureSampleBaseClampToEdge(video, samp, uv)'
    : 'textureSampleLevel(video, samp, uv, 0.0)'}.rgb;
  textureStore(dst, vec2i(id.xy), 0, ${luma
    ? 'vec4f(dot(c, vec3f(0.299, 0.587, 0.114)), 0.0, 0.0, 0.0)'
    : 'vec4f(c, 0.0)'});
}`

// Pixel shuffle + nearest residual while drawing. Luma models add chroma from
// a plain bilinear upscale of the source.
const presentWGSL = (source, luma) => `
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var video: ${source};
@group(0) @binding(2) var net: texture_2d_array<f32>;
@group(0) @binding(3) var inp: texture_2d_array<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let o = vec2u(pos.xy);
  let lr = vec2i(o / 2u);
  let sub = (o.y & 1u) * 2u + (o.x & 1u);
  let src = textureLoad(inp, lr, 0, 0);
  ${luma ? `
  let y = textureLoad(net, lr, 0, 0)[sub] + src.x;
  let uv = pos.xy / (vec2f(textureDimensions(net)) * 2.0);
  let base = ${source === 'texture_external'
    ? 'textureSampleBaseClampToEdge(video, samp, uv)'
    : 'textureSampleLevel(video, samp, uv, 0.0)'}.rgb;
  return vec4f(base + (y - dot(base, vec3f(0.299, 0.587, 0.114))), 1.0);` : `
  return vec4f(textureLoad(net, lr, 0, 0)[sub] + src.x,
               textureLoad(net, lr, 1, 0)[sub] + src.y,
               textureLoad(net, lr, 2, 0)[sub] + src.z, 1.0);`}
}`

export class SRRunner {
  static async create(device, model, { width = 854, height = 480, format = 'rgba8unorm', external = false } = {}) {
    const r = new SRRunner()
    Object.assign(r, { device, model, width, height, external })
    const luma = model.cin === 1
    const source = external ? 'texture_external' : 'texture_2d<f32>'
    r.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' })
    const tex = (channels) => device.createTexture({
      size: [width, height, Math.max(1, Math.ceil(channels / 4))],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    })
    r.textures = [tex(model.cin), ...model.layers.map((l) => tex(l.cout))]
    r.views = r.textures.map((t) => t.createView({ dimension: '2d-array' }))
    const compute = (code) => device.createComputePipelineAsync({
      layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    })
    r.inputPipeline = await compute(inputWGSL(source, luma))
    r.convs = await Promise.all(model.layers.map((l, i) => compute(convWGSL(l, i < model.layers.length - 1))))
    r.convGroups = r.convs.map((p, i) => device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: r.views[i] }, { binding: 1, resource: r.views[i + 1] }],
    }))
    const module = device.createShaderModule({ code: presentWGSL(source, luma) })
    r.present = await device.createRenderPipelineAsync({
      layout: 'auto', vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    })
    return r
  }

  /** `source` is a GPUTextureView, or a fresh GPUExternalTexture each frame. */
  encode(encoder, source, targetView) {
    const { device, width, height } = this
    const groups = [Math.ceil(width / 8), Math.ceil(height / 8)]
    const run = (pipeline, bindGroup) => {
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, bindGroup)
      pass.dispatchWorkgroups(...groups)
      pass.end()
    }
    run(this.inputPipeline, device.createBindGroup({
      layout: this.inputPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: this.sampler }, { binding: 1, resource: source },
        { binding: 2, resource: this.views[0] }],
    }))
    this.convs.forEach((p, i) => run(p, this.convGroups[i]))

    const entries = [{ binding: 2, resource: this.views.at(-1) }, { binding: 3, resource: this.views[0] }]
    if (this.model.cin === 1) entries.push({ binding: 0, resource: this.sampler }, { binding: 1, resource: source })
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: targetView, loadOp: 'clear', storeOp: 'store' }],
    })
    pass.setPipeline(this.present)
    pass.setBindGroup(0, device.createBindGroup({ layout: this.present.getBindGroupLayout(0), entries }))
    pass.draw(3)
    pass.end()
  }

  destroy() {
    this.textures.forEach((t) => t.destroy())
  }
}
