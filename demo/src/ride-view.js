// Draws ducks that ride something, with the scenery of each ride. Physics axes: z is up.

import * as THREE from 'three';
import { MOUTH_OPENING, plant, readShell, shellMaterials, snapshot } from './scene.js';

const COLOURS = { yellow: 0xffc800, blue: 0x1f4f8c, black: 0x26292d, white: 0xf4efe0, grey: 0xc2c7cc, red: 0xe8402a, wood: 0x8a5a34 };
const matt = (color) => new THREE.MeshLambertMaterial({ color });

// A flat picture on the ground, painted in metres with y to the left of x.
export function ground(scene, width, height, paint, { x = 0, y = 0, scale = 200 } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = width * scale;
  canvas.height = height * scale;
  const g = canvas.getContext('2d');
  g.setTransform(scale, 0, 0, -scale, (width / 2 - x) * scale, (height / 2 + y) * scale);
  paint(g);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), new THREE.MeshLambertMaterial({ map, transparent: true }));
  mesh.position.set(x, y, 0);
  mesh.receiveShadow = true;
  scene.add(mesh);
}

const profile = [[0, 0], [.03, 0], [.03, .006], [.021, .008], [.006, .07], [0, .07]].map(([r, z]) => new THREE.Vector2(r, z));
export function cone(scene, x, y, color = 0xff7a1a) {
  const mesh = new THREE.Mesh(new THREE.LatheGeometry(profile, 20).rotateX(Math.PI / 2), matt(color));
  mesh.position.set(x, y, 0);
  mesh.castShadow = true;
  scene.add(mesh);
  return mesh;
}

export class RideView {
  // `view` lends its canvas, renderer and duck shapes. `camera` says where to look from; see `draw`.
  constructor(view, world, index, data, { camera, bushes, ropes = [], paints }) {
    this.canvas = view.canvas;
    this.renderer = view.renderer;
    this.world = world;
    this.place = camera;
    this.scene = new THREE.Scene();
    this.sun = plant(this.scene, bushes);
    this.camera = new THREE.PerspectiveCamera(48, 1, .02, 40);
    this.camera.up.set(0, 0, 1);
    this.look = new THREE.Vector3();
    this.orbit = 0;
    this.build(view.shell, readShell(index, data), paints);
    this.ropes = ropes.map((names) => this.rope(names));
    addEventListener('resize', () => this.resize());
    this.resize();
    this.settle();
  }

  build(duckParts, props, paints = []) {
    const duckLook = shellMaterials(), bodies = new Map();
    this.groups = [];
    this.ids = [];
    this.mouths = [];
    this.world.riders.forEach(({ prefix }, rider) => {
      const colours = { ...COLOURS, ...paints[rider] };
      const look = Object.fromEntries(Object.entries(colours).map(([name, color]) =>
        [name, new THREE.MeshStandardMaterial({ color, roughness: name === 'black' ? .75 : .45 })]));
      for (const [parts, materials] of [[props, look], [duckParts, duckLook]]) for (const { body, colour, geometry } of parts) {
        const id = body === 'world' ? 0 : this.world.body(prefix + body);
        if (!bodies.has(id)) {
          const group = new THREE.Group();
          bodies.set(id, group);
          this.scene.add(group);
          this.groups.push(group);
          this.ids.push(id);
        }
        const mesh = new THREE.Mesh(geometry, materials[colour]);
        mesh.castShadow = mesh.receiveShadow = true;
        bodies.get(id).add(mesh);
        if (body === 'mouth') this.mouths[rider] = bodies.get(id);
      }
    });
    this.bodies = bodies;
  }

  // A cord from a fixed point to a point on a moving body.
  rope(names) {
    const { model } = this.world, [fixed, tie] = names.map((name) => this.world.id('mjOBJ_SITE', name));
    const spot = (site) => new THREE.Vector3(...model.site_pos.subarray(3 * site, 3 * site + 3));
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(.0022, .0022, 1, 8), matt(0xf4efe0));
    mesh.castShadow = true;
    this.scene.add(mesh);
    return { mesh, from: spot(fixed), tie: spot(tie), group: this.bodies.get(model.site_bodyid[tie]) };
  }

  // Call after every control step, so that drawing can blend between the last two.
  stepped(jump = false) {
    this.before = this.now;
    this.now = snapshot(this.world.data, this.ids);
    if (jump) this.before = this.now;
  }

  settle() {
    this.stepped(true);
    const { at, heading } = this.place();
    this.look.set(...at);
    this.heading = heading;
    this.orbit = 0;
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    this.camera.aspect = width / height;
    this.camera.fov = width < height ? 62 : 48;
    this.camera.updateProjectionMatrix();
  }

  // The camera stands `far` behind `at` and `up` above the floor, looking along `heading`.
  // `free` leaves it where the person turned it.
  draw(blend, seconds) {
    this.groups.forEach((group, i) => {
      const a = this.before[i], b = this.now[i], share = a.p.distanceToSquared(b.p) > .01 ? 1 : blend;
      group.position.lerpVectors(a.p, b.p, share);
      group.quaternion.slerpQuaternions(a.q, b.q, share);
      group.updateMatrixWorld();
    });
    this.mouths.forEach((mouth, i) => mouth.rotateY(MOUTH_OPENING * this.world.riders[i].mouth));
    for (const { mesh, from, tie, group } of this.ropes) {
      const to = group.localToWorld(tie.clone()), along = to.clone().sub(from);
      mesh.position.copy(from).lerp(to, .5);
      mesh.scale.y = along.length();
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along.normalize());
    }
    const { at, heading, far, up, free } = this.place(), ease = (rate) => 1 - Math.exp(-rate * seconds);
    const turn = heading - this.heading;
    this.heading += Math.atan2(Math.sin(turn), Math.cos(turn)) * ease(2.5);
    if (!free) this.orbit *= 1 - ease(.8);
    this.look.lerp(new THREE.Vector3(...at), ease(12));
    const angle = this.heading + this.orbit, reach = far * (this.camera.aspect < 1 ? 1.2 : 1), { x, y, z } = this.look;
    this.camera.position.set(x - reach * Math.cos(angle), y - reach * Math.sin(angle), up);
    this.camera.lookAt(x, y, z);
    this.sun.position.set(x + .4, y - 2, 3);
    this.sun.target.position.set(x, y, 0);
    this.renderer.render(this.scene, this.camera);
  }
}
