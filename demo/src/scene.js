// Draws the duck, the pitch and the garden around it. Physics axes: z is up.

import * as THREE from 'three';

const COLOURS = { yellow: 0xffc800, deep_blue: 0x144a8c, black: 0x24272c };
export const MOUTH_OPENING = .45;  // radians
const GOAL = { x: 1.5, half: .25, height: .25, depth: .2 };

export function readShell({ unit, parts }, buffer) {
  let at = 0;
  return parts.map(({ body, colour, vertices, triangles }) => {
    const take = (Type, count) => {
      const values = new Type(buffer, at, count);
      at += values.byteLength;
      return values;
    };
    const geometry = new THREE.BufferGeometry();
    const position = Float32Array.from(take(Int16Array, 3 * vertices), (value) => value * unit);
    geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
    geometry.setIndex(new THREE.BufferAttribute(take(Uint16Array, 3 * triangles), 1));
    geometry.setAttribute('normal', new THREE.BufferAttribute(take(Int8Array, 3 * vertices), 3, true));
    at += at % 2;
    return { body, colour, geometry };
  });
}

function pitchTexture() {
  const scale = 360, canvas = document.createElement('canvas');  // 3.6 m by 3 m, x from -1.6
  canvas.width = 3.6 * scale;
  canvas.height = 3 * scale;
  const g = canvas.getContext('2d');
  g.setTransform(scale, 0, 0, -scale, 1.6 * scale, 1.5 * scale);
  for (let i = 0; i < 9; i++) {
    g.fillStyle = i % 2 ? '#5cb04c' : '#69bd57';
    g.fillRect(-1.6 + .4 * i, -1.5, .41, 3);
  }
  g.strokeStyle = '#fffdf4';
  g.lineWidth = .022;
  g.strokeRect(-1.3, -1.3, 2.8, 2.6);
  g.strokeRect(1.1, -.55, .4, 1.1);
  g.beginPath();
  g.moveTo(.1, -1.3);
  g.lineTo(.1, 1.3);
  g.moveTo(.45, 0);
  g.arc(.1, 0, .35, 0, 7);
  g.stroke();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function ballTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const g = canvas.getContext('2d');
  g.fillStyle = '#ff7a1a';
  g.fillRect(0, 0, 256, 128);
  g.fillStyle = '#fffdf4';
  for (let i = 0; i < 4; i++) g.fillRect(64 * i, 0, 20, 128);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

const lambert = (color) => new THREE.MeshLambertMaterial({ color });

// Bushes in a ring around the middle.
const ring = (i) => {
  const angle = i * 2.399963, far = 5 + 2.6 * ((i * .618) % 1);
  return [far * Math.cos(angle), far * Math.sin(angle)];
};

// Lawn, bushes, sky and light. Returns the sun, which has to follow whatever is being watched.
export function plant(scene, bush = ring) {
  scene.background = new THREE.Color(0xa9dcf5);
  scene.fog = new THREE.Fog(0xa9dcf5, 6, 16);
  const lawn = new THREE.Mesh(new THREE.CircleGeometry(18, 48), lambert(0x519f45));
  lawn.position.z = -.002;
  lawn.receiveShadow = true;
  scene.add(lawn);
  const bushes = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 3), lambert(0xffffff), 84);
  const place = new THREE.Matrix4(), tints = [0x3f8f49, 0x4d9e4c, 0x35803f].map((c) => new THREE.Color(c));
  for (let i = 0; i < 84; i++) {
    const size = .22 + .26 * ((i * .414) % 1);
    place.makeScale(size, size, size * (.8 + .5 * ((i * .73) % 1))).setPosition(...bush(i), .1);
    bushes.setMatrixAt(i, place);
    bushes.setColorAt(i, tints[i % 3]);
  }
  scene.add(bushes);
  scene.add(new THREE.HemisphereLight(0xe8f7ff, 0x86b070, 2.1));
  const sun = new THREE.DirectionalLight(0xfff2d6, 2.6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -1.4, right: 1.4, top: 1.4, bottom: -1.4, near: .5, far: 7 });
  sun.shadow.bias = -.0004;
  sun.shadow.normalBias = .004;
  sun.shadow.radius = 3;
  scene.add(sun, sun.target);
  return sun;
}

export const shellMaterials = () => Object.fromEntries(Object.entries(COLOURS).map(([name, color]) =>
  [name, new THREE.MeshStandardMaterial({ color, roughness: name === 'black' ? .6 : .38 })]));

// Where bodies are now, to blend with where they were a step earlier.
export const snapshot = (data, ids) => ids.map((id) => ({
  p: new THREE.Vector3(...data.xpos.subarray(3 * id, 3 * id + 3)),
  q: new THREE.Quaternion(data.xquat[4 * id + 1], data.xquat[4 * id + 2], data.xquat[4 * id + 3], data.xquat[4 * id]),
}));

// Page position just above a point of the scene, or nothing if it's behind the camera.
export function pagePosition(position, { camera, canvas }) {
  const point = position.clone();
  point.z += .1;
  point.project(camera);
  return point.z < 1 ? [(point.x + 1) / 2 * canvas.clientWidth, (1 - point.y) / 2 * canvas.clientHeight] : null;
}

export class View {
  constructor(canvas, shellIndex, shellData, duck) {
    this.canvas = canvas;
    this.duck = duck;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    this.sun = plant(this.scene);
    this.camera = new THREE.PerspectiveCamera(46, 1, .02, 40);
    this.camera.up.set(0, 0, 1);
    this.look = new THREE.Vector3(0, 0, .14);
    this.heading = 0;
    this.orbit = 0;
    this.distance = .72;
    this.far = .95;    // when it follows the duck
    this.lifted = 0;
    this.raycaster = new THREE.Raycaster();
    this.garden();
    this.goal();
    this.ball = new THREE.Mesh(new THREE.SphereGeometry(.035, 32, 20),
      new THREE.MeshStandardMaterial({ map: ballTexture(), roughness: .55 }));
    this.ball.castShadow = true;
    this.scene.add(this.ball);
    this.robot(shellIndex, shellData);
    this.before = this.now = this.snapshot();
    addEventListener('resize', () => this.resize());
    this.resize();
  }

  garden() {
    const { scene } = this;
    const pitch = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 3), new THREE.MeshLambertMaterial({ map: pitchTexture() }));
    pitch.position.set(.2, 0, 0);
    pitch.receiveShadow = true;
    scene.add(pitch);
    const pole = new THREE.CylinderGeometry(.006, .006, .3, 8).rotateX(Math.PI / 2);
    const cloth = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(
      [0, 0, .3, 0, 0, .21, -.1, 0, .255], 3));
    cloth.computeVertexNormals();
    for (const [x, y] of [[-1.3, -1.3], [-1.3, 1.3], [1.5, -1.3], [1.5, 1.3]]) {
      const stick = new THREE.Mesh(pole, lambert(0xfffdf4)), flag = new THREE.Mesh(cloth,
        new THREE.MeshLambertMaterial({ color: 0xffc800, side: THREE.DoubleSide }));
      stick.position.set(x, y, .15);
      flag.position.set(x, y, 0);
      stick.castShadow = flag.castShadow = true;
      scene.add(stick, flag);
    }
  }

  goal() {
    const { x, half, height, depth } = GOAL, group = new THREE.Group();
    const white = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: .4 });
    const bar = (from, to) => {
      const a = new THREE.Vector3(...from), b = new THREE.Vector3(...to);
      const mesh = new THREE.Mesh(new THREE.CylinderGeometry(.01, .01, a.distanceTo(b) + .02, 14), white);
      mesh.position.copy(a).lerp(b, .5);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
      mesh.castShadow = true;
      group.add(mesh);
    };
    bar([x, -half, 0], [x, -half, height]);
    bar([x, half, 0], [x, half, height]);
    bar([x, -half, height], [x, half, height]);
    const lines = [], step = .04, back = x + depth;
    for (let y = -half; y <= half + 1e-6; y += step / 2 * 1.25) lines.push(x, y, height, back, y, height, back, y, height, back, y, 0);
    for (let z = 0; z <= height + 1e-6; z += .025) {
      lines.push(back, -half, z, back, half, z);
      for (const y of [-half, half]) lines.push(x, y, z, back, y, z);
    }
    for (let d = 0; d <= depth + 1e-6; d += .025)
      for (const y of [-half, half]) lines.push(x + d, y, 0, x + d, y, height);
    for (let d = .025; d < depth; d += .025) lines.push(x + d, -half, height, x + d, half, height);
    const net = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
    group.add(new THREE.LineSegments(net, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: .6 })));
    this.scene.add(group);
    this.net = group;
  }

  // Whether the goal and the ball are to be seen.
  set pitch(on) { this.net.visible = this.ball.visible = on; }

  robot(index, data) {
    const materials = shellMaterials();
    this.bodies = new Map();
    for (const { body, colour, geometry } of this.shell = readShell(index, data)) {
      if (!this.bodies.has(body)) {
        const group = new THREE.Group();
        group.name = body;
        this.bodies.set(body, group);
        this.scene.add(group);
      }
      const mesh = new THREE.Mesh(geometry, materials[colour]);
      mesh.castShadow = mesh.receiveShadow = true;
      this.bodies.get(body).add(mesh);
    }
    this.ids = [...this.bodies.keys()].map((name) => this.duck.body(name));
    // Easier to grab than the thin real outline.
    this.handle = new THREE.Mesh(new THREE.SphereGeometry(.12, 12, 8), new THREE.MeshBasicMaterial());
    this.handle.scale.z = 1.35;
  }

  snapshot() {
    return snapshot(this.duck.data, [...this.ids ?? [], this.duck.ball]);
  }

  // Call after every control step, so that drawing can blend between the last two.
  stepped(jump = false) {
    this.before = this.now;
    this.now = this.snapshot();
    if (jump) this.before = this.now;
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    // Keep enough width in view on an upright phone.
    this.camera.fov = width < height ? 62 : 46;
    this.camera.updateProjectionMatrix();
  }

  // `chase` follows the duck from behind; otherwise the camera stays on its side.
  draw(blend, seconds, chase) {
    const groups = [...this.bodies.values(), this.ball];
    groups.forEach((group, i) => {
      group.position.lerpVectors(this.before[i].p, this.now[i].p, blend);
      group.quaternion.slerpQuaternions(this.before[i].q, this.now[i].q, blend);
    });
    this.bodies.get('mouth').rotateY(MOUTH_OPENING * this.duck.mouth);
    const trunk = this.bodies.get('trunk_base').position;
    this.handle.position.set(trunk.x, trunk.y, trunk.z + .05);
    this.handle.updateMatrixWorld();
    const ease = (rate) => 1 - Math.exp(-rate * seconds), upright = this.camera.aspect < 1;
    if (chase) {  // let the duck turn a little before the camera does
      const turn = this.duck.pose[2] - this.heading;
      this.heading += Math.atan2(Math.sin(turn), Math.cos(turn)) * ease(2.2);
      this.orbit *= 1 - ease(1.5);
    }
    this.distance += ((chase ? this.far : .72) * (upright ? 1.15 : 1) - this.distance) * ease(2);
    this.lifted += (Math.max(0, trunk.z - .13) - this.lifted) * ease(5);
    this.look.x += (trunk.x - this.look.x) * ease(this.duck.hand.holding ? 2 : 7);
    this.look.y += (trunk.y - this.look.y) * ease(this.duck.hand.holding ? 2 : 7);
    const angle = this.heading + this.orbit, c = Math.cos(angle), s = Math.sin(angle), up = .6 * this.lifted;
    this.camera.position.set(this.look.x - this.distance * c, this.look.y - this.distance * s, .12 + .36 * this.distance + up);
    this.camera.lookAt(this.look.x + .12 * c, this.look.y + .12 * s, .14 + up);
    this.sun.position.set(this.look.x + .4, this.look.y - 2, 3);
    this.sun.target.position.set(this.look.x, this.look.y, 0);
    this.renderer.render(this.scene, this.camera);
  }

  // Direction from the duck to the camera, seen from above.
  get toCamera() { return this.heading + this.orbit + Math.PI; }

  ray(event) {
    const box = this.canvas.getBoundingClientRect();
    this.raycaster.setFromCamera(new THREE.Vector2(
      (event.clientX - box.left) / box.width * 2 - 1, 1 - (event.clientY - box.top) / box.height * 2), this.camera);
    return this.raycaster.ray;
  }

  // Whether the pointer is on the duck. If so, prepares `drag` to follow it.
  touches(event) {
    this.ray(event);
    const [hit] = this.raycaster.intersectObject(this.handle);
    if (!hit) return false;
    const facing = this.camera.getWorldDirection(new THREE.Vector3()).setZ(0).normalize();
    this.plane = new THREE.Plane().setFromNormalAndCoplanarPoint(facing, hit.point);
    this.grabbed = hit.point;
    return true;
  }

  drag(event) {
    const point = this.ray(event).intersectPlane(this.plane, new THREE.Vector3());
    return point && point.sub(this.grabbed).toArray();
  }

  // Page position just above the duck's head.
  above() { return pagePosition(this.bodies.get('head_roll').position, this); }
}
