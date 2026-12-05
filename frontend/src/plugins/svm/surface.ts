import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { Line2 } from 'three/examples/jsm/lines/Line2.js'
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js'
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js'
import type { SceneAdapter } from '../../registry'
import { metrics, plotBounds, readField } from './field'
import type { Field } from './field'
import { contourTarget, targetColors } from '../../core/lesson/targets'
import type { SceneTarget } from '../../core/lesson/targets'
import { axisLabel } from '../../core/scene/axisLabel'

function marker(label: number, support: boolean) {
  const icon = document.createElement('canvas')
  icon.width = icon.height = 40
  const ctx = icon.getContext('2d')!
  if (support) {
    ctx.strokeStyle = '#283b40'
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.arc(20, 20, 17, 0, Math.PI * 2)
    ctx.stroke()
  }
  ctx.fillStyle = label === 0 ? '#22648c' : '#a34814'
  ctx.beginPath()
  if (label === 0) ctx.arc(20, 20, 9, 0, Math.PI * 2)
  else { ctx.moveTo(20, 8); ctx.lineTo(31, 29); ctx.lineTo(9, 29); ctx.closePath() }
  ctx.fill()
  const texture = new THREE.CanvasTexture(icon)
  texture.colorSpace = THREE.SRGBColorSpace
  return new THREE.PointsMaterial({ size: 17, sizeAttenuation: false, map: texture, transparent: true, depthTest: false })
}

const mount: SceneAdapter = (canvas, preset) => {
  let renderer: THREE.WebGLRenderer
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true }) }
  catch { throw new Error('The 3D view requires WebGL 2. You can still view the results in 2D.') }
  renderer.setClearColor(0xf7faf7)
  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 100)
  camera.position.set(3.4, 3, 4.7)
  const controls = new OrbitControls(camera, canvas)
  controls.enablePan = false
  controls.minDistance = 2.3
  controls.maxDistance = 13
  controls.update()
  const grid = new THREE.GridHelper(3.5, 14, 0x91a8a1, 0xd4dfd9)
  scene.add(grid)
  const axisOrigin = new THREE.Vector3(-1.7, 0, 1.7)
  const labels = [
    axisLabel('x₁', new THREE.Vector3(-0.85, 0, 1.7)),
    axisLabel('x₂', new THREE.Vector3(-1.7, 0, 0.85)),
    axisLabel('f(x)', new THREE.Vector3(-1.7, 1.3, 1.7)),
  ]
  const axes = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(labels.flatMap(label => [axisOrigin, label.position])),
    new THREE.LineBasicMaterial({ color: 0x82958c }),
  )
  scene.add(axes, ...labels)
  const group = new THREE.Group()
  scene.add(group)
  const skin = new THREE.MeshBasicMaterial({
    vertexColors: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  })
  const contours = [-1, 0, 1].map(level => ({
    target: contourTarget(level), bounds: new THREE.Box3(),
    material: new LineMaterial({ color: targetColors[contourTarget(level)], dashed: level !== 0,
      dashSize: 0.06, gapSize: 0.035, transparent: true }),
  }))
  let target: SceneTarget | null = null
  const markers = [marker(0, false), marker(0, true), marker(1, false), marker(1, true)]
  const cool = new THREE.Color(0x91c6df), warm = new THREE.Color(0xeeb78c)
  const points = preset.dataset
  const render = () => renderer.render(scene, camera)
  function focusContour() {
    const center = new THREE.Vector3()
    for (const entry of contours) {
      const selected = entry.target === target
      entry.material.linewidth = selected ? 4.5 : 1.6
      entry.material.opacity = target && !selected ? 0.35 : 1
      if (selected && !entry.bounds.isEmpty()) entry.bounds.getCenter(center)
    }
    camera.position.add(center.clone().sub(controls.target))
    controls.target.copy(center)
    controls.update()
    render()
  }
  function clearGeometry() {
    group.traverse(object => {
      if ('geometry' in object && object.geometry instanceof THREE.BufferGeometry) object.geometry.dispose()
    })
    group.clear()
  }
  function draw(field?: Field) {
    clearGeometry()
    for (const entry of contours) entry.bounds.makeEmpty()
    const [xmin, xmax, ymin, ymax] = field?.bounds ?? plotBounds(points)
    const scale = 3 / Math.max(xmax - xmin, ymax - ymin)
    const height = field ? 1.2 / Math.max(1, ...field.scores.map(Math.abs), ...field.pointScores.map(Math.abs)) : 1
    const xyz = (x: number, y: number, score: number) => new THREE.Vector3(
      (x - (xmin + xmax) / 2) * scale, score * height, -(y - (ymin + ymax) / 2) * scale,
    )
    if (field) {
      const { rows, cols, scores } = field
      const positions: number[] = [], colors: number[] = [], indices: number[] = []
      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          const i = row * cols + col
          positions.push(...xyz(xmin + col / (cols - 1) * (xmax - xmin), ymin + row / (rows - 1) * (ymax - ymin), scores[i]).toArray())
          colors.push(...(scores[i] < 0 ? cool : warm).toArray())
          if (row + 1 < rows && col + 1 < cols) indices.push(i, i + 1, i + cols + 1, i, i + cols + 1, i + cols)
        }
      }
      const geometry = new THREE.BufferGeometry()
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
      geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
      geometry.setIndex(indices)
      group.add(new THREE.Mesh(geometry, skin))
      for (const { level, paths } of field.contours) {
        const entry = contours[level + 1]
        for (const path of paths) {
          const vertices = path.map(([x, y]) => xyz(x, y, level))
          for (const point of vertices) entry.bounds.expandByPoint(point)
          const geometry = new LineGeometry().setPositions(vertices.flatMap(point => point.toArray()))
          const line = new Line2(geometry, entry.material)
          if (level !== 0) line.computeLineDistances()
          group.add(line)
        }
      }
    }
    const positions: THREE.Vector3[][] = [[], [], [], []]
    points.forEach(([x, y, label], i) => positions[2 * label + (field?.support[i] ?? 0)].push(xyz(x, y, field?.pointScores[i] ?? 0)))
    positions.forEach((vertices, i) => {
      if (!vertices.length) return
      const cloud = new THREE.Points(new THREE.BufferGeometry().setFromPoints(vertices), markers[i])
      cloud.renderOrder = 2
      group.add(cloud)
    })
    focusContour()
  }
  function resize() {
    const width = canvas.clientWidth, height = canvas.clientHeight
    if (!width || !height) return
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(width, height, false)
    camera.aspect = width / height
    camera.updateProjectionMatrix()
    render()
  }
  canvas.setAttribute('aria-label', 'SVM decision surface with height f(x₁, x₂). Drag to rotate.')
  controls.addEventListener('change', render)
  const observer = new ResizeObserver(resize)
  observer.observe(canvas)
  resize()
  draw()
  return {
    apply(frame) {
      const field = readField(frame, points.length)
      draw(field)
      return metrics(field, preset)
    },
    highlight(next) { target = next; focusContour() },
    get visibleTargets() { return contours.filter(entry => !entry.bounds.isEmpty()).map(entry => entry.target) },
    dispose() {
      observer.disconnect()
      controls.dispose()
      clearGeometry()
      grid.dispose()
      axes.geometry.dispose()
      axes.material.dispose()
      for (const label of labels) { label.material.map?.dispose(); label.material.dispose() }
      for (const mat of markers) { mat.map?.dispose(); mat.dispose() }
      skin.dispose()
      for (const entry of contours) entry.material.dispose()
      renderer.dispose()
      renderer.forceContextLoss()
    },
  }
}
export default mount
