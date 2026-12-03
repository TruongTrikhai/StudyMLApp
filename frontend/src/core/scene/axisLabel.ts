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
  sprite.position.copy(position)
  sprite.scale.set(0.44, 0.22, 1)
  sprite.renderOrder = 3
  return sprite
}
