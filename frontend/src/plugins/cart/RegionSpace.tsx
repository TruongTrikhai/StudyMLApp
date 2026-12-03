import { useEffect, useEffectEvent, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { axisLabel } from '../../core/scene/axisLabel'
import type { DecisionMap } from './regions'
import type { CartNode } from './tree'
import { useCart } from './CartContext'

function drawMap(scene: THREE.Scene, map: DecisionMap) {
  const { xmin, xmax, ymin, ymax } = map.bounds
  const x = (v: number) => 3 * (v - xmin) / (xmax - xmin) - 1.5
  const z = (v: number) => 1.5 - 3 * (v - ymin) / (ymax - ymin)
  const group = new THREE.Group()
  const positions: number[] = [], colors: number[] = [], planes: number[] = []
  const frontLeft = [-1.5, 0, 1.5], frontRight = [1.5, 0, 1.5]
  const backLeft = [-1.5, 0, -1.5], backRight = [1.5, 0, -1.5]
  const outlines = [...frontLeft, ...frontRight, ...frontRight, ...backRight,
    ...backRight, ...backLeft, ...backLeft, ...frontLeft]
  for (const r of map.regions) {
    const left = x(r.xmin), right = x(r.xmax), front = z(r.ymin), back = z(r.ymax)
    positions.push(
      left, 0, front, right, 0, front, right, 0, back,
      left, 0, front, right, 0, back, left, 0, back,
    )
    const color = new THREE.Color(map.colors.get(r.label)!.fill)
    for (let i = 0; i < 6; i++) colors.push(color.r, color.g, color.b)
  }
  for (const s of map.splits) {
    const a = [x(s.x1), 0, z(s.y1)], b = [x(s.x2), 0, z(s.y2)]
    const c = [b[0], 0.65, b[2]], d = [a[0], 0.65, a[2]]
    planes.push(...a, ...b, ...c, ...a, ...c, ...d)
    outlines.push(...a, ...b, ...b, ...c, ...c, ...d, ...d, ...a)
  }
  function geometry(vertices: number[]) {
    const result = new THREE.BufferGeometry()
    result.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3))
    return result
  }
  const floor = new THREE.Mesh(geometry(positions), new THREE.MeshBasicMaterial({ vertexColors: true,
    side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }))
  floor.geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3))
  const walls = new THREE.Mesh(geometry(planes), new THREE.MeshBasicMaterial({
    color: '#47746c', side: THREE.DoubleSide, transparent: true, opacity: 0.2, depthWrite: false,
  }))
  const lines = new THREE.LineSegments(geometry(outlines), new THREE.LineBasicMaterial({ color: '#50736b' }))
  const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.045, 10, 8), new THREE.MeshBasicMaterial(), map.points.length)
  const transform = new THREE.Matrix4()
  map.points.forEach((p, i) => {
    dots.setMatrixAt(i, transform.makeTranslation(x(p.x), 0.048, z(p.y)))
    dots.setColorAt(i, new THREE.Color(map.colors.get(p.label)!.ink))
  })
  const tint = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({
    color: '#227799', opacity: 0.34, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  }))
  tint.rotation.x = -Math.PI / 2
  const border = new THREE.LineLoop(geometry([-.5,0,-.5, .5,0,-.5, .5,0,.5, -.5,0,.5]),
    new THREE.LineBasicMaterial({ color: '#133e54' }))
  const cut = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.65), new THREE.MeshBasicMaterial({
    color: '#126780', opacity: .48, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  }))
  const ring = new THREE.Mesh(new THREE.RingGeometry(.075, .105, 32), new THREE.MeshBasicMaterial({
    color: '#173e39', side: THREE.DoubleSide,
  }))
  ring.rotation.x = -Math.PI / 2
  group.add(floor, walls, lines, dots, tint, border, cut, ring)
  scene.add(group)
  function highlight(node: CartNode | undefined, index: number | null) {
    tint.visible = border.visible = !!node
    cut.visible = !!node && node.left !== -1
    if (node) {
      const box = map.nodeBounds[node.id]
      const width = x(box.xmax) - x(box.xmin), depth = z(box.ymin) - z(box.ymax)
      const cx = (x(box.xmax) + x(box.xmin)) / 2, cz = (z(box.ymax) + z(box.ymin)) / 2
      tint.position.set(cx, .006, cz)
      tint.scale.set(width, depth, 1)
      border.position.set(cx, .012, cz)
      border.scale.set(width, 1, depth)
      if (cut.visible) {
        const alongZ = node.feature === 0
        cut.rotation.y = alongZ ? Math.PI / 2 : 0
        cut.scale.x = alongZ ? depth : width
        cut.position.set(alongZ ? x(node.threshold) : cx, .325, alongZ ? cz : z(node.threshold))
      }
    }
    ring.visible = index !== null
    if (index !== null) ring.position.set(x(map.points[index].x), .02, z(map.points[index].y))
  }
  function pickPoint(camera: THREE.Camera, rect: DOMRect, px: number, py: number) {
    const projection = new THREE.Vector3()
    let nearest: number | null = null
    let distance = 10 // CSS pixels, independent of canvas pixel ratio or zoom.
    map.points.forEach((p, i) => {
      projection.set(x(p.x), .048, z(p.y)).project(camera)
      if (Math.abs(projection.z) > 1) return
      const dx = (projection.x + 1) * rect.width / 2 + rect.left - px
      const dy = (1 - projection.y) * rect.height / 2 + rect.top - py
      const d = Math.hypot(dx, dy)
      if (d < distance) { nearest = i; distance = d }
    })
    return nearest
  }
  function dispose() {
    scene.remove(group)
    dots.dispose()
    for (const obj of [floor, walls, lines, dots, tint, border, cut, ring]) {
      obj.geometry.dispose()
      obj.material.dispose()
    }
  }
  return { highlight, pickPoint, dispose }
}

export default function RegionSpace({ map }: { map: DecisionMap }) {
  const host = useRef<HTMLDivElement>(null)
  const viewport = useRef<{ scene: THREE.Scene; render: () => void } | null>(null)
  const drawing = useRef<ReturnType<typeof drawMap> | null>(null)
  const { selected, pointIndex, selectPoint } = useCart()
  const choosePoint = useEffectEvent(selectPoint)
  const [unavailable, setUnavailable] = useState(false)
  useEffect(() => {
    let renderer: THREE.WebGLRenderer
    try { renderer = new THREE.WebGLRenderer({ antialias: true }) }
    catch { setUnavailable(true); return }
    const element = renderer.domElement
    host.current!.appendChild(element)
    element.setAttribute('role', 'img')
    element.setAttribute('aria-label', 'Lát cắt CART trong không gian 3D. Kéo để xoay.')
    renderer.setClearColor('#f6faf7')
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 80)
    camera.position.set(3.1, 3.5, 4.2)
    const controls = new OrbitControls(camera, element)
    let press: { x: number; y: number; id: number } | null = null
    function pointerDown(e: PointerEvent) {
      press = e.button === 0 && e.isPrimary ? { x: e.clientX, y: e.clientY, id: e.pointerId } : null
    }
    function pointerMove(e: PointerEvent) {
      if (press && Math.hypot(e.clientX - press.x, e.clientY - press.y) > 5) press = null
    }
    function pointerUp(e: PointerEvent) {
      pointerMove(e)
      if (press?.id !== e.pointerId) return
      press = null
      const index = drawing.current?.pickPoint(camera, element.getBoundingClientRect(), e.clientX, e.clientY)
      if (index != null) choosePoint(index)
    }
    element.addEventListener('pointerdown', pointerDown)
    element.addEventListener('pointermove', pointerMove)
    element.addEventListener('pointerup', pointerUp)
    controls.enablePan = false
    controls.minDistance = 3
    controls.maxDistance = 10
    controls.maxPolarAngle = Math.PI * 0.47
    controls.update()
    const labels = [axisLabel('x₁', new THREE.Vector3(1.57, 0, 1.69)), axisLabel('x₂', new THREE.Vector3(-1.69, 0, -1.55))]
    scene.add(...labels)
    const render = () => renderer.render(scene, camera)
    viewport.current = { scene, render }
    controls.addEventListener('change', render)
    const resize = () => {
      if (!element.clientWidth || !element.clientHeight) return
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
      renderer.setSize(element.clientWidth, element.clientHeight, false)
      camera.aspect = element.clientWidth / element.clientHeight
      camera.updateProjectionMatrix()
      render()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(element)
    resize()
    return () => {
      viewport.current = null
      observer.disconnect()
      element.removeEventListener('pointerdown', pointerDown)
      element.removeEventListener('pointermove', pointerMove)
      element.removeEventListener('pointerup', pointerUp)
      controls.dispose()
      for (const label of labels) { label.material.map?.dispose(); label.material.dispose() }
      renderer.dispose()
      renderer.forceContextLoss()
      element.remove()
    }
  }, [])
  useEffect(() => {
    if (!viewport.current) return
    const current = drawMap(viewport.current.scene, map)
    drawing.current = current
    return () => { current.dispose(); drawing.current = null }
  }, [map])
  useEffect(() => {
    drawing.current?.highlight(selected, pointIndex)
    viewport.current?.render()
  }, [map, selected, pointIndex])
  if (unavailable) return <p role="status">Trình duyệt cần WebGL 2 để vẽ lát cắt 3D. Chọn 2D để xem các vùng lá.</p>
  return <div ref={host} />
}
