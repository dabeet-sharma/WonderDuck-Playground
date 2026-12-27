// Servo control, motor and load-dependent gear friction (the BAM "M6" model).

const FRICTION_ROW = 1;        // mjCNSTR_FRICTION_DOF
const PHYSICS_DT = .005;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export class Servos {
  // `places` holds the index of each joint in qpos, of its speed in qvel, and of its motor in ctrl.
  constructor(model, data, motor, places) {
    Object.assign(this, { model, data, motor, places });
    this.smooth = null;
  }

  reset() { this.smooth = null; }

  drive(target) {
    const { data, model, motor: m, places } = this;
    const { qpos, qvel, ctrl, qfrc_bias: bias, qfrc_constraint: constraint } = data;
    const type = data.efc_type, id = data.efc_id, efc = data.efc_force, actuator = data.qfrc_actuator;
    const friction = new Float64Array(model.nv);
    for (let row = 0; row < data.nefc; row++) if (type[row] === FRICTION_ROW) friction[id[row]] += efc[row];
    const first = !this.smooth, reach = m.max_velocity * PHYSICS_DT;
    if (first) this.smooth = places.map(({ q }) => qpos[q]);
    const loss = model.dof_frictionloss, damping = model.dof_damping;
    places.forEach(({ q, dof, ctrl: out }, i) => {
      const speed = qvel[dof];
      if (!first) this.smooth[i] = clamp(target[i], this.smooth[i] - reach, this.smooth[i] + reach);
      const error = this.smooth[i] - qpos[q];
      const duty = Math.abs(error) > m.deadband ? clamp(m.error_gain * m.error_gain_ratio * m.kp * error, -1, 1) : 0;
      ctrl[out] = m.kt * m.vin * duty / m.R - m.kt ** 2 * speed / m.R;
      const outside = constraint[dof] - bias[dof] - friction[dof], inside = actuator[dof];
      const slow = Math.exp(-(Math.abs(speed / m.dtheta_stribeck) ** m.alpha));
      let total = m.friction_base + Math.abs(outside * m.load_friction_external - inside * m.load_friction_motor);
      total += slow * (m.friction_stribeck
        + Math.abs(outside * m.load_friction_external_stribeck - inside * m.load_friction_motor_stribeck));
      if (Math.sign(outside) !== Math.sign(inside)) {
        if (Math.abs(outside) < Math.abs(inside)) total += slow * m.load_friction_external_quad * outside ** 2;
        else if (Math.abs(outside) > Math.abs(inside)) total += slow * m.load_friction_motor_quad * inside ** 2;
      }
      loss[dof] = total;
      damping[dof] = m.friction_viscous;
    });
  }
}
