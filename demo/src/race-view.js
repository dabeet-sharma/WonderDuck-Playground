// Draws the race: the road, two karts and their ducks. Physics axes: z is up.

import * as THREE from 'three';
import { MOUTH_OPENING, pagePosition, plant, readShell, shellMaterials, snapshot } from './scene.js';

const PAINTS = [0xe8402a, 0x119aa0];   // yours, the duck's
const KART_COLOURS = { white: 0xf4efe0, yellow: 0xffc800, rubber: 0x26292d, plate: 0xd6249e };
const LANES = ['#0c9c40', '#1f5ae0'];
const ROAD = .66, KERB = .74;
const LAWN = '#519f45';

function roadTexture(race, width, height) {
  const scale = 440, canvas = document.createElement('canvas');
  canvas.width = width * scale;
  canvas.height = height * scale;
  const g = canvas.getContext('2d');
  g.fillStyle = LAWN;
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.setTransform(scale, 0, 0, -scale, canvas.width / 2, canvas.height / 2);
  g.lineJoin = 'round';
  const loop = (track, wide, style, dash = []) => {
    g.beginPath();
    track.points.forEach(([x, y]) => g.lineTo(x, y));
    g.closePath();
    g.lineWidth = wide;
    g.strokeStyle = style;
    g.setLineDash(dash);
    g.stroke();
  };
  const middle = race.track.beside(race.laneGap / 2), dash = middle.length / 2 / Math.round(middle.length / .2);
  loop(middle, KERB, '#fffdf4');
  loop(middle, KERB, '#e8402a', [dash, dash]);
  loop(middle, ROAD, '#5b6470');
  race.lanes.forEach(({ track }, i) => loop(track, .02, LANES[i]));
  const [x, y, yaw] = middle.at(middle.locate(race.track.at(race.line))[0]);
  g.translate(x, y);
  g.rotate(yaw);
  for (let row = 0; row < 2; row++) for (let i = 0; i < 12; i++) {
    g.fillStyle = (row + i) % 2 ? '#24272c' : '#fffdf4';
    g.fillRect(-.055 + .055 * row, -ROAD / 2 + ROAD / 12 * i, .056, ROAD / 12);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function bannerTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 128;
  const g = canvas.getContext('2d');
  g.fillStyle = '#ffd100';
  g.fillRect(0, 0, 1024, 128);
  for (let row = 0; row < 4; row++) for (let i = 0; i < 32; i++) {
    if (i > 5 && i < 26) continue;
    g.fillStyle = (row + i) % 2 ? '#24272c' : '#fffdf4';
    g.fillRect(32 * i, 32 * row, 32, 32);
  }
  g.fillStyle = '#10366a';
  g.font = '600 88px Fredoka, "Trebuchet MS", sans-serif';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText('Duck Prix', 512, 68);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

export class RaceView {
  // `view` lends its canvas, renderer and duck shapes.
  constructor(view, race, kartIndex, kartData) {
    this.canvas = view.canvas;
    this.renderer = view.renderer;
    this.race = race;
    this.scene = new THREE.Scene();
    this.sun = plant(this.scene);
    this.camera = new THREE.PerspectiveCamera(52, 1, .02, 40);
    this.camera.up.set(0, 0, 1);
    this.look = new THREE.Vector3();
    this.heading = this.orbit = 0;
    this.road();
    this.racers(view.shell, readShell(kartIndex, kartData));
    this.settle();
    addEventListener('resize', () => this.resize());
    this.resize();
  }

  road() {
    const { race, scene } = this, width = 4.9, height = 3.7;
    const road = new THREE.Mesh(new THREE.PlaneGeometry(width, height),
      new THREE.MeshLambertMaterial({ map: roadTexture(race, width, height) }));
    road.receiveShadow = true;
    scene.add(road);
    // Cones round the outside of the bends.
    const spots = [], outside = race.track.beside(race.laneGap + .27), { bend, count } = race.lanes[0];
    for (let i = 0; i < count; i += 5) {
      if (bend[i] < 1) continue;
      const [x, y] = race.lanes[0].point(i + 4);
      spots.push(outside.at(outside.locate([x, y])[0]));
    }
    const profile = [[0, 0], [.03, 0], [.03, .006], [.021, .008], [.006, .07], [0, .07]].map(([r, z]) => new THREE.Vector2(r, z));
    const cones = new THREE.InstancedMesh(new THREE.LatheGeometry(profile, 20).rotateX(Math.PI / 2),
      new THREE.MeshLambertMaterial({ color: 0xff7a1a }), spots.length);
    spots.forEach(([x, y], i) => cones.setMatrixAt(i, new THREE.Matrix4().makeTranslation(x, y, 0)));
    cones.castShadow = true;
    scene.add(cones);
    // The gate over the start line.
    const [x, y, yaw] = race.track.at(race.line), gate = new THREE.Group();
    const white = new THREE.MeshLambertMaterial({ color: 0xfffdf4 });
    const left = .26, right = -race.laneGap - .26, tall = .62;
    for (const side of [left, right]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(.012, .012, tall, 14).rotateX(Math.PI / 2), white);
      post.position.set(0, side, tall / 2);
      post.castShadow = true;
      gate.add(post);
    }
    const plain = new THREE.MeshLambertMaterial({ color: 0xffd100 }), printed = new THREE.MeshLambertMaterial({ map: bannerTexture() });
    const banner = new THREE.Mesh(new THREE.BoxGeometry(left - right, .1, .012), [plain, plain, plain, plain, printed, printed]);
    // Upright across the road, readable from behind the karts.
    banner.setRotationFromMatrix(new THREE.Matrix4().makeBasis(
      new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(-1, 0, 0)));
    banner.position.set(0, (left + right) / 2, tall - .05);
    banner.castShadow = true;
    gate.add(banner);
    gate.position.set(x, y, 0);
    gate.rotation.z = yaw;
    scene.add(gate);
  }

  racers(duckParts, kartParts) {
    const duckLook = shellMaterials();
    this.groups = [];
    this.ids = [];
    this.mouths = [];
    this.heads = [];
    this.race.world.karts.forEach(({ prefix }, index) => {
      const kartLook = Object.fromEntries(Object.entries({ ...KART_COLOURS, paint: PAINTS[index] }).map(([name, color]) =>
        [name, new THREE.MeshStandardMaterial({ color, roughness: name === 'rubber' ? .8 : .45 })]));
      const bodies = new Map();
      const add = (parts, look) => parts.forEach(({ body, colour, geometry }) => {
        if (!bodies.has(body)) {
          const group = new THREE.Group();
          bodies.set(body, group);
          this.scene.add(group);
          this.groups.push(group);
          this.ids.push(this.race.world.body(prefix + body));
        }
        const mesh = new THREE.Mesh(geometry, look[colour]);
        mesh.castShadow = mesh.receiveShadow = true;
        bodies.get(body).add(mesh);
      });
      add(kartParts, kartLook);
      add(duckParts, duckLook);
      this.mouths.push(bodies.get('mouth'));
      this.heads.push(bodies.get('head_roll'));
    });
  }

  // Call after every control step, so that drawing can blend between the last two.
  stepped(jump = false) {
    this.before = this.now;
    this.now = snapshot(this.race.world.data, this.ids);
    if (jump) this.before = this.now;
  }

  // Puts the camera straight behind the person's kart.
  settle() {
    this.stepped(true);
    const [x, y, yaw] = this.race.world.karts[0].pose;
    this.heading = yaw;
    this.orbit = 0;
    this.look.set(x, y, 0);
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    this.camera.aspect = width / height;
    this.camera.fov = width < height ? 66 : 52;
    this.camera.updateProjectionMatrix();
  }

  draw(blend, seconds) {
    this.groups.forEach((group, i) => {
      const a = this.before[i], b = this.now[i];
      // A kart that was lifted back onto the road jumps there.
      const share = a.p.distanceToSquared(b.p) > .01 ? 1 : blend;
      group.position.lerpVectors(a.p, b.p, share);
      group.quaternion.slerpQuaternions(a.q, b.q, share);
    });
    this.mouths.forEach((mouth, i) => mouth.rotateY(MOUTH_OPENING * this.race.world.karts[i].mouth));
    const ease = (rate) => 1 - Math.exp(-rate * seconds), upright = this.camera.aspect < 1;
    const { x, y } = this.groups[0].position, turn = this.race.world.karts[0].pose[2] - this.heading;
    this.heading += Math.atan2(Math.sin(turn), Math.cos(turn)) * ease(3.5);
    this.orbit *= 1 - ease(this.race.time ? .8 : 0);
    this.look.x += (x - this.look.x) * ease(12);
    this.look.y += (y - this.look.y) * ease(12);
    const angle = this.heading + this.orbit, c = Math.cos(angle), s = Math.sin(angle), far = upright ? .74 : .62;
    this.camera.position.set(this.look.x - far * c, this.look.y - far * s, .4);
    this.camera.lookAt(this.look.x + .3 * c, this.look.y + .3 * s, upright ? .1 : .13);
    this.sun.position.set(this.look.x + .4, this.look.y - 2, 3);
    this.sun.target.position.set(this.look.x, this.look.y, 0);
    this.renderer.render(this.scene, this.camera);
  }

  // Page position above a racer's head.
  above(index) { return pagePosition(this.heads[index].position, this); }
}
