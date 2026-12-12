import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { axisLabel, disposeAxisLabel } from '../../core/scene/axisLabel'
import type { PcaSpace } from './space'
import type { Phase } from './PcaContext'

function populate(scene: THREE.Scene, { axes, halfSizes, points, feet }: PcaSpace) {
  const origin = new THREE.Vector3()
  const corner = (a: number, b: number) => axes[0].clone().multiplyScalar(a * halfSizes[0])
    .addScaledVector(axes[1], b * halfSizes[1])
  const corners = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)]
  const surface = new THREE.BufferGeometry().setFromPoints(corners)
  surface.setIndex([0, 1, 2, 0, 2, 3])
  const plane = new THREE.Mesh(surface, new THREE.MeshBasicMaterial({
    color: '#68aaa3', opacity: 0.23, transparent: true, side: THREE.DoubleSide, depthWrite: false,
  }))
  const border = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(corners),
    new THREE.LineBasicMaterial({ color: '#739b94' }))
  const gridLines = [-0.5, 0.5].flatMap(t => [corner(t, -1), corner(t, 1), corner(-1, t), corner(1, t)])
  const grid = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(gridLines),
    new THREE.LineBasicMaterial({ color: '#c8dcd6' }))
  scene.add(plane, border, grid)

  const colors = ['#176e55', '#216589', '#784d89']
  const labels: THREE.Sprite[] = []
  axes.forEach((axis, i) => {
    const length = halfSizes[i] + 0.1
    const arrow = new THREE.ArrowHelper(axis.clone().normalize(), origin, length, colors[i], 0.065, 0.043)
    const negative = new THREE.Line(new THREE.BufferGeometry().setFromPoints([origin, axis.clone().multiplyScalar(-halfSizes[i])]),
      new THREE.LineDashedMaterial({ color: colors[i], dashSize: 0.025, gapSize: 0.018 }))
    const label = axisLabel('PC' + (i + 1), axis.clone().multiplyScalar(length + 0.09))
    labels.push(label)
    scene.add(arrow, negative.computeLineDistances(), label)
  })

  const sphere = new THREE.SphereGeometry(1, 14, 10)
  const cloud = new THREE.InstancedMesh(sphere, new THREE.MeshBasicMaterial({ color: '#245d79' }), points.length)
  cloud.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
  // The unit sphere contains every path. Allow for the rendered marker radius.
  cloud.boundingSphere = new THREE.Sphere(origin, 1.03)
  const transform = new THREE.Matrix4().makeScale(0.027, 0.027, 0.027)
  const moving = new THREE.Vector3()
  const center = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: '#203630' }))
  center.scale.setScalar(0.023)
  const meanLabel = axisLabel('μ', origin)
  meanLabel.center.set(0.82, 0.12)
  labels.push(meanLabel)
  const overlay = { transparent: true, depthTest: false, depthWrite: false }
  const selected = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: '#b04317', ...overlay }))
  selected.scale.setScalar(0.033)
  const source = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: '#526961' }))
  source.scale.setScalar(0.019)
  const foot = new THREE.Mesh(new THREE.RingGeometry(0.032, 0.045, 32),
    new THREE.MeshBasicMaterial({ color: '#774298', side: THREE.DoubleSide, ...overlay }))
  const residual = new THREE.Line(new THREE.BufferGeometry().setFromPoints([origin, origin]),
    new THREE.LineBasicMaterial({ color: '#976fa6', ...overlay }))
  const vector = new THREE.ArrowHelper(axes[0], origin, 1, '#00786b')
  const discarded = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(points.flatMap((point, i) => [point, feet[i]])),
    new THREE.LineBasicMaterial({ color: '#85569a', ...overlay }))
  discarded.renderOrder = 3
  // Keep the dot and hollow marker readable on either side of the translucent plane.
  residual.renderOrder = 4
  selected.renderOrder = 5
  foot.renderOrder = 6
  plane.renderOrder = -1
  scene.add(cloud, center, meanLabel, source, residual, selected, foot, vector, discarded)
  let progress = -1, selectedIndex = -1
  let focus: Phase | null = null
  return {
    foot, labels,
    get progress() { return progress },
    // Compare only the geometry. The previous packet and its coordinate functions can be released.
    matches(next: PcaSpace) {
      return points.length === next.points.length &&
        axes.every((axis, i) => axis.equals(next.axes[i]) && halfSizes[i] === next.halfSizes[i]) &&
        points.every((point, i) => point.equals(next.points[i]) && feet[i].equals(next.feet[i]))
    },
    update(space: PcaSpace, index: number, t: number, phase: Phase) {
      if (t !== progress) {
        for (let i = 0; i < points.length; i++) {
          space.positionAt(i, t, moving)
          cloud.setMatrixAt(i, transform.setPosition(moving))
        }
        cloud.instanceMatrix.needsUpdate = true
        progress = t
      }
      if (index !== selectedIndex || phase !== focus) {
        source.position.copy(points[index])
        foot.position.copy(feet[index])
        residual.geometry.setFromPoints([source.position, foot.position])
        residual.geometry.computeBoundingSphere()
        const onPlane = phase === 'project'
        const tip = onPlane ? foot.position : source.position
        const length = tip.length()
        vector.visible = phase !== 'variance' && length > 0
        if (vector.visible) {
          vector.setDirection(tip.clone().normalize())
          vector.setLength(length, Math.min(0.06, length / 3), Math.min(0.035, length / 5))
          vector.setColor(onPlane ? '#66408a' : '#00786b')
        }
        discarded.visible = phase === 'variance'
        plane.material.opacity = phase === 'center' ? 0.23 : 0.36
        selectedIndex = index
        focus = phase
      }
      space.positionAt(index, t, selected.position)
    },
  }
}

function createPlot(space: PcaSpace) {
  const canvas = document.createElement('canvas')
  let renderer: THREE.WebGLRenderer
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true }) }
  catch { return null }
  canvas.setAttribute('role', 'img')
  canvas.setAttribute('aria-label', '3D point cloud and PC1–PC2 plane')
  renderer.setClearColor('#f6faf7')
  const scene = new THREE.Scene()
  const drawing = populate(scene, space)
  return {
    renderer, scene, drawing,
    dispose() {
      scene.traverse(object => {
        if (object instanceof THREE.Sprite) disposeAxisLabel(object)
        if (object instanceof THREE.InstancedMesh) object.dispose()
        if (object instanceof THREE.Mesh || object instanceof THREE.Line) {
          object.geometry.dispose()
          object.material.dispose()
        }
      })
      renderer.dispose()
      renderer.forceContextLoss()
    },
  }
}

// A preset owns one GPU scene. The figure and its controls still unmount between runs.
export function useProjectionPlot() {
  const plot = useRef<ReturnType<typeof createPlot>>(null)
  useEffect(() => () => {
    plot.current?.dispose()
    plot.current = null
  }, [])
  return plot
}

export default function ProjectionPlot({ plot, space, index, progress, phase, onPick }: {
  plot: ReturnType<typeof useProjectionPlot>
  space: PcaSpace; index: number; progress: number; phase: Phase; onPick: (index: number) => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const update = useRef<((index: number, progress: number, phase: Phase) => void) | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  useLayoutEffect(() => {
    if (plot.current && (plot.current.renderer.getContext().isContextLost() || !plot.current.drawing.matches(space))) {
      plot.current.dispose()
      plot.current = null
    }
    plot.current ??= createPlot(space)
    if (!plot.current) { setUnavailable(true); return }
    const { renderer, scene, drawing } = plot.current
    const canvas = renderer.domElement
    host.current!.appendChild(canvas)
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 20)
    const [pc1, pc2, pc3] = space.axes
    const handedness = Math.sign(pc1.clone().cross(pc2).dot(pc3))
    camera.up.copy(pc3).normalize()
    camera.position.copy(pc1).multiplyScalar(-0.8).addScaledVector(pc2, -3.4 * handedness).addScaledVector(pc3, 2.3)
    const controls = new OrbitControls(camera, canvas)
    controls.enablePan = false
    controls.minZoom = 0.5
    controls.maxZoom = 5
    controls.update()
    const render = () => {
      drawing.foot.quaternion.copy(camera.quaternion)
      renderer.render(scene, camera)
    }
    controls.addEventListener('change', render)
    update.current = (i, t, phase) => { drawing.update(space, i, t, phase); render() }
    const size = new THREE.Vector2()
    const resize = (initial: boolean) => {
      const { clientWidth: width, clientHeight: height } = canvas
      if (!width || !height) return
      const ratio = Math.min(window.devicePixelRatio, 2)
      renderer.getSize(size)
      const changed = width !== size.x || height !== size.y || ratio !== renderer.getPixelRatio()
      if (!changed && !initial) return
      const aspect = width / height
      const halfHeight = Math.max(0.86, 1.48 / aspect)
      camera.left = -halfHeight * aspect
      camera.right = -camera.left
      camera.top = halfHeight
      camera.bottom = -halfHeight
      camera.updateProjectionMatrix()
      const labelHeight = Math.max(0.14, 24 * (2 * halfHeight / height))
      for (const label of drawing.labels) label.scale.set(2 * labelHeight, labelHeight, 1)
      if (changed) renderer.setDrawingBufferSize(width, height, ratio)
      // The first update draws the selected point and the correctly sized scene together.
      if (!initial) render()
    }
    resize(true)
    const observer = new ResizeObserver(() => resize(false))
    observer.observe(canvas)

    let press: { id: number; x: number; y: number } | null = null
    const cancelPick = () => { press = null }
    const down = (e: PointerEvent) => {
      press = e.isPrimary && e.button === 0 ? { id: e.pointerId, x: e.clientX, y: e.clientY } : null
    }
    const move = (e: PointerEvent) => {
      if (press && Math.hypot(e.clientX - press.x, e.clientY - press.y) > 5) cancelPick()
    }
    const up = (e: PointerEvent) => {
      move(e)
      if (press?.id !== e.pointerId) return
      cancelPick()
      const rect = canvas.getBoundingClientRect()
      const screen = new THREE.Vector3()
      let nearest = -1, distance = 10, depth = Infinity
      space.points.forEach((_, i) => {
        space.positionAt(i, drawing.progress, screen).project(camera)
        const dx = rect.left + (1 + screen.x) * rect.width / 2 - e.clientX
        const dy = rect.top + (1 - screen.y) * rect.height / 2 - e.clientY
        const d = Math.hypot(dx, dy)
        if (Math.abs(screen.z) <= 1 && (d < distance || (d === distance && screen.z < depth))) {
          nearest = i; distance = d; depth = screen.z
        }
      })
      if (nearest >= 0) onPick(nearest)
    }
    canvas.addEventListener('pointerdown', down)
    canvas.addEventListener('pointermove', move)
    canvas.addEventListener('pointerup', up)
    canvas.addEventListener('pointercancel', cancelPick)
    return () => {
      update.current = null
      observer.disconnect()
      controls.removeEventListener('change', render)
      controls.dispose()
      canvas.removeEventListener('pointerdown', down)
      canvas.removeEventListener('pointermove', move)
      canvas.removeEventListener('pointerup', up)
      canvas.removeEventListener('pointercancel', cancelPick)
      canvas.remove()
    }
  }, [plot, space, onPick])
  useLayoutEffect(() => { update.current?.(index, progress, phase) }, [space, index, progress, phase])
  return <div ref={host} className="pca-viewport">{unavailable &&
    <p role="status">The 3D scene requires WebGL 2. You can still select a point to view its coordinates below.</p>}</div>
}
