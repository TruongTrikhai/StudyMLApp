import {
  Camera, DataTexture, DataUtils, FloatType, HalfFloatType, Mesh, PlaneGeometry, RedFormat,
  Scene, ShaderMaterial, UnsignedByteType, Vector2, WebGLRenderer,
} from 'three'
import type { DecodedTensor } from '../protocol/protocol'

export type ValueRange = readonly [number, number]

export function tensorRange(tensor: DecodedTensor): ValueRange {
  if (tensor.minmax) return tensor.minmax
  let low = Infinity, high = -Infinity
  for (const sample of tensor.values) {
    const value = tensor.dtype === 'u16' ? DataUtils.fromHalfFloat(sample) : sample
    low = Math.min(low, value)
    high = Math.max(high, value)
  }
  if (!Number.isFinite(low) || !Number.isFinite(high)) throw new Error('The heatmap needs finite values.')
  return [low, high]
}

const fragmentShader = `
  varying vec2 sampleUV;
  uniform sampler2D samples;
  uniform bool encoded;
  uniform vec2 sourceRange;
  uniform vec2 colorRange;
  uniform float scale;
  void main() {
    float raw = texture2D(samples, sampleUV).r;
    float value = encoded ? mix(sourceRange.x, sourceRange.y, raw) : raw * scale;
    float span = colorRange.y - colorRange.x;
    float t = span > 0.0 ? clamp((value - colorRange.x) / span, 0.0, 1.0) : 0.5;
    vec3 low = vec3(31., 50., 103.);
    vec3 mid = vec3(36., 147., 137.);
    vec3 high = vec3(249., 218., 112.);
    vec3 rgb = t < 0.5 ? mix(low, mid, 2.0 * t) : mix(mid, high, 2.0 * t - 1.0);
    gl_FragColor = vec4(rgb / 255.0, 1.0);
  }`

// Each plane is a row-major H×W matrix. For C×H×W, upload just the selected channel.
export function mountTensorScene(host: HTMLElement) {
  const renderer = new WebGLRenderer({ antialias: false })
  const canvas = renderer.domElement
  canvas.setAttribute('role', 'img')
  host.appendChild(canvas)
  const uniforms = {
    samples: { value: null as DataTexture | null },
    encoded: { value: false }, scale: { value: 1 },
    sourceRange: { value: new Vector2() }, colorRange: { value: new Vector2() },
  }
  const material = new ShaderMaterial({ uniforms, fragmentShader,
    vertexShader: `varying vec2 sampleUV;
      void main() {
        sampleUV = vec2(uv.x, 1.0 - uv.y);
        gl_Position = vec4(position.xy, 0., 1.);
      }`,
    depthWrite: false, depthTest: false, toneMapped: false,
  })
  const geometry = new PlaneGeometry(2, 2)
  const scene = new Scene()
  const camera = new Camera()
  scene.add(new Mesh(geometry, material))

  return {
    draw(tensor: DecodedTensor, channel: number, range: ValueRange, label: string) {
      const { shape, values, dtype } = tensor
      const [height, width] = shape.slice(-2)
      const channels = shape.length === 3 ? shape[0] : 1
      if ((shape.length !== 2 && shape.length !== 3) || !height || !width
        || !Number.isInteger(channel) || channel < 0 || channel >= channels
        || values.length !== channels * height * width) throw new Error('Expected an H × W or C × H × W tensor.')
      if (Math.max(height, width) > renderer.capabilities.maxTextureSize) throw new Error('Tensor exceeds the WebGL texture size limit.')
      const size = width * height
      const plane = values.subarray(channel * size, (channel + 1) * size)
      const type = { u8: UnsignedByteType, u16: HalfFloatType, f32: FloatType }[dtype]
      const texture = new DataTexture(plane, width, height, RedFormat, type)
      texture.needsUpdate = true
      uniforms.samples.value?.dispose()
      uniforms.samples.value = texture
      // Unsigned byte samples arrive normalized to [0, 1]. Half/float samples are already scalar values.
      const [low, high] = tensor.minmax ?? [0, 255]
      const scale = range[1] - range[0] > 3.4e38 ? 0.5 : 1
      uniforms.encoded.value = dtype === 'u8'
      uniforms.scale.value = scale
      uniforms.sourceRange.value.set(low * scale, high * scale)
      uniforms.colorRange.value.set(range[0] * scale, range[1] * scale)
      canvas.setAttribute('aria-label', label)
      renderer.setSize(width, height, false)
      renderer.render(scene, camera)
    },
    dispose() {
      uniforms.samples.value?.dispose()
      uniforms.samples.value = null
      geometry.dispose()
      material.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
      canvas.remove()
    },
  }
}
