// A physics scene with one or more ducks riding something. Each skill adds what is special about it.

import { Servos } from './servos.js';

export const CONTROL_DT = .02;

export class Rider {
  constructor(world, prefix) {
    const { model, data, settings } = world, joint = (name) => world.id('mjOBJ_JOINT', prefix + name);
    this.world = world;
    this.prefix = prefix;
    this.trunk = world.body(`${prefix}trunk_base`);
    this.root = model.jnt_qposadr[joint('root_freejoint')];
    this.rootSpeed = model.jnt_dofadr[joint('root_freejoint')];
    this.servos = new Servos(model, data, world.motor, settings.joints.map((name) => ({
      q: model.jnt_qposadr[joint(name)], dof: model.jnt_dofadr[joint(name)],
      ctrl: world.id('mjOBJ_ACTUATOR', prefix + name) })));
    this.limits = settings.joints.map((name) => [0, 1].map((end) => model.jnt_range[2 * joint(name) + end]));
    this.mouth = 0;
    this.rest();
  }

  // Forget the past. `waiting` holds the commands that the servos have not received yet.
  rest() {
    this.targets = this.joints;
    this.waiting = Array(this.world.settings.lag).fill(this.targets);
    this.servos.reset();
  }

  get joints() { return this.servos.places.map(({ q }) => this.world.data.qpos[q]); }
  get speeds() { return this.servos.places.map(({ dof }) => this.world.data.qvel[dof]); }
  get gyro() { return [...this.world.data.qvel.subarray(this.rootSpeed + 3, this.rootSpeed + 6)]; }
  get position() { return [...this.world.data.qpos.subarray(this.root, this.root + 3)]; }

  // The unit vector that points down, in the trunk's frame.
  get gravity() {
    const { data, down } = this.world, m = data.xmat, t = 9 * this.trunk;
    return [0, 1, 2].map((i) => m[t + i] * down[0] + m[t + 3 + i] * down[1] + m[t + 6 + i] * down[2]);
  }

  get upright() { return this.world.data.xmat[9 * this.trunk + 8]; }

  get pose() {
    const { data } = this.world, m = data.xmat, t = 9 * this.trunk;
    return [data.qpos[this.root], data.qpos[this.root + 1], Math.atan2(m[t + 3], m[t])];
  }

  drive() {
    this.waiting.push(this.targets);
    this.servos.drive(this.waiting.shift());
  }
}

export class SkillWorld {
  constructor(mujoco, scene, settings, robot, prefixes = ['']) {
    this.mujoco = mujoco;
    this.settings = settings;
    this.motor = robot.motor;
    this.model = mujoco.MjModel.from_xml_string(scene);
    this.data = new mujoco.MjData(this.model);
    this.down = [0, 0, -1];
    this.substeps = Math.round(CONTROL_DT / settings.timestep);
    this.id = (kind, name) => mujoco.mj_name2id(this.model, mujoco.mjtObj[kind].value ?? mujoco.mjtObj[kind], name);
    this.body = (name) => this.id('mjOBJ_BODY', name);
    this.start();
    this.riders = prefixes.map((prefix) => new Rider(this, prefix));
  }

  start() {
    this.mujoco.mj_resetData(this.model, this.data);
    this.data.qpos.set(this.settings.qpos);
    this.data.qvel.set(this.settings.qvel);
    this.mujoco.mj_forward(this.model, this.data);
    this.riders?.forEach((rider) => rider.rest());
  }

  // One 20 ms control period. `after` runs behind every physics step.
  step(after) {
    for (let i = 0; i < this.substeps; i++) {
      for (const rider of this.riders) rider.drive();
      this.mujoco.mj_step(this.model, this.data);
      after?.();
    }
  }
}
