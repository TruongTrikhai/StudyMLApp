import { useEffect, useEffectEvent, useRef, useState } from 'react'
import {
  AmbientLight, Color, CubicBezierCurve3, DirectionalLight, Mesh, MeshPhongMaterial,
  OrthographicCamera, Scene, TubeGeometry, Vector3, WebGLRenderer,
} from 'three'

interface Props {
  query: number
  queryCount: number
  weights: number[]
  blocked: Uint8Array
}

function mountBeams(canvas: HTMLCanvasElement) {
  const renderer = new WebGLRenderer({ canvas, antialias: true })
  renderer.setClearColor('#132d2b')
  const scene = new Scene()
  const camera = new OrthographicCamera(0, 1, 1, 0, 0.1, 500)
  camera.position.z = 200
  const light = new DirectionalLight(0xffffff, 1.5)
  light.position.set(-1, 2, 4)
  scene.add(light, new AmbientLight(0xffffff, 1.1))
  const low = new Color('#297c77'), high = new Color('#a3ffcb')
  const beams: Mesh<TubeGeometry, MeshPhongMaterial>[] = []
  function clear() {
    for (const beam of beams) {
      scene.remove(beam)
      beam.geometry.dispose()
      beam.material.dispose()
    }
    beams.length = 0
  }
  return {
    draw({ query, queryCount, weights, blocked }: Props) {
      const width = canvas.clientWidth, height = canvas.clientHeight
      if (!width || !height) return
      clear()
      const ratio = Math.min(window.devicePixelRatio, 2)
      if (camera.right !== width || camera.top !== height || renderer.getPixelRatio() !== ratio) {
        renderer.setDrawingBufferSize(width, height, ratio)
        camera.right = width
        camera.top = height
        camera.updateProjectionMatrix()
      }
      // Place the ends at token-row centers. The orthographic camera keeps their widths comparable.
      const y = (index: number, count: number) => height * (1 - (index + 0.5) / count)
      const from = y(query, queryCount)
      weights.forEach((weight, key) => {
        if (blocked[key] || weight <= 0) return
        const to = y(key, weights.length)
        const curve = new CubicBezierCurve3(
          new Vector3(-1, from, 0), new Vector3(width * 0.42, from, 24),
          new Vector3(width * 0.58, to, 24), new Vector3(width + 1, to, 0),
        )
        const geometry = new TubeGeometry(curve, 40, 12 * weight, 12, false)
        const material = new MeshPhongMaterial({ color: low.clone().lerp(high, weight), shininess: 16 })
        const beam = new Mesh(geometry, material)
        beams.push(beam)
        scene.add(beam)
      })
      renderer.render(scene, camera)
    },
    dispose() {
      clear()
      renderer.dispose()
      renderer.forceContextLoss()
    },
  }
}

export default function BeamCanvas(props: Props) {
  const host = useRef<HTMLDivElement>(null)
  const drawing = useRef<ReturnType<typeof mountBeams> | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const draw = useEffectEvent(() => drawing.current?.draw(props))
  useEffect(() => {
    const canvas = document.createElement('canvas')
    canvas.setAttribute('role', 'img')
    canvas.setAttribute('aria-label', '3D attention beams for the selected query')
    try { drawing.current = mountBeams(canvas) }
    catch { setUnavailable(true); return }
    host.current!.appendChild(canvas)
    const observer = new ResizeObserver(() => draw())
    observer.observe(canvas)
    return () => {
      observer.disconnect()
      drawing.current?.dispose()
      drawing.current = null
      canvas.remove()
    }
  }, [])
  useEffect(() => { draw() }, [props.query, props.queryCount, props.weights, props.blocked])
  return <div className="attention-beam-canvas" ref={host}>
    {unavailable && <span role="status">3D beams require WebGL 2. See the weights in the matrix below.</span>}
  </div>
}
