import * as THREE from 'three'

export function axisLabel(text: string, position: THREE.Vector3) {
  const image = document.createElement('canvas')
  image.width = 96
  image.height = 48
  const ctx = image.getContext('2d')!
  ctx.font = '600 29px "Segoe UI", sans-serif'
  ctx.textAlign = 'center'
  ctx.fillStyle = '#23403b'
  ctx.fillText(text, 48, 32)
  const texture = new THREE.CanvasTexture(image)
  texture.colorSpace = THREE.SRGBColorSpace
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false }))
  // A rendered geometry keeps a dispose listener for its renderer. Give this label its own lifetime.
  sprite.geometry = sprite.geometry.clone()
  sprite.position.copy(position)
  sprite.scale.set(0.44, 0.22, 1)
  sprite.renderOrder = 3
  return sprite
}

export function disposeAxisLabel(label: THREE.Sprite) {
  label.geometry.dispose()
  label.material.map?.dispose()
  label.material.dispose()
}
