// Many WonderDucks stepped in parallel on the CPU, with the fitted servo model.
//
// The servo law and the friction follow ServoController and bam's M6 model line
// by line, so a policy meets the same motors here as in infer_velocity.py.
// Built on first use by fastsim.py. Not thread safe: one pool, one caller.

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>
#include <mujoco/mjxmacro.h>

#define NJ 14
#define MAX_LAG 16

typedef struct {  // Same order as SERVO_FIELDS in fastsim.py.
  double kt, R, gain, max_velocity, deadband;
  double friction_base, friction_stribeck, load_motor, load_external;
  double load_motor_stribeck, load_external_stribeck, load_motor_quad, load_external_quad;
  double dtheta_stribeck, alpha, viscous;
} Servo;

typedef struct {
  mjModel* m;
  mjData* d;
  double history[MAX_LAG][NJ];
  double smooth[NJ];
  int head, lag;
  double vin, friction_scale;
  double gap[2];  // No contact should fall between these two places along x.
  int below;      // A floor that should not be touched, such as the one under a beam; -1 for none.
  // A turning rope: on, axis x, axis y, axis height, radius, angle (0 at the bottom), turns in rad/s.
  double rope[7];
  double rope_near;  // Smallest distance between rope and robot in the last control step.
} Env;

typedef struct {
  mjModel* base;
  int n, substeps;
  Env* env;
  Servo servo;
  double *body_mass, *body_inertia, *body_ipos;  // Nominal values.
  int qadr[NJ], vadr[NJ], foot_geom[2], foot_site[2], trunk;
  int rope_geom;      // A geom without contacts that stands for the rope.
  double rope_reach;  // Distances are measured up to this far.
  int loose;  // Root body of a loose object whose floor contact is not the robot's, or 0.
} Pool;

// A full copy of the model takes 12 MB, nearly all of it meshes that no robot
// changes. Those stay shared; everything small is copied.
#define SHARED_BYTES 65536

static mjModel* model_copy(const mjModel* base) {
  mjModel* m = malloc(sizeof(mjModel));
  *m = *base;
  MJMODEL_POINTERS_PREAMBLE(base)
#define X(type, name, rows, columns) {                                   \
    size_t bytes = sizeof(type) * (size_t)(base->rows) * (size_t)(columns); \
    if (bytes && bytes < SHARED_BYTES) {                                 \
      m->name = malloc(bytes);                                           \
      memcpy(m->name, base->name, bytes);                                \
    } }
#define XNV X
  MJMODEL_POINTERS
#undef XNV
#undef X
  return m;
}

static void model_free(mjModel* m) {
  const mjModel* base = m;
  MJMODEL_POINTERS_PREAMBLE(base)
#define X(type, name, rows, columns) {                                   \
    size_t bytes = sizeof(type) * (size_t)(base->rows) * (size_t)(columns); \
    if (bytes && bytes < SHARED_BYTES) free(m->name); }
#define XNV X
  MJMODEL_POINTERS
#undef XNV
#undef X
  free(m);
}

static double sign(double x) { return (x > 0) - (x < 0); }

Pool* pool_new(const char* path, int n, int substeps, const double* servo, const int* joints,
               const int* foot_geom, const int* foot_site, int trunk) {
  mjModel* base = mj_loadModel(path, NULL);
  if (!base) return NULL;
  Pool* p = calloc(1, sizeof(Pool));
  p->n = n;
  p->substeps = substeps;
  p->trunk = trunk;
  memcpy(&p->servo, servo, sizeof(Servo));
  p->env = calloc(n, sizeof(Env));
  for (int j = 0; j < NJ; j++) {  // Given in actuator order.
    p->qadr[j] = base->jnt_qposadr[joints[j]];
    p->vadr[j] = base->jnt_dofadr[joints[j]];
  }
  memcpy(p->foot_geom, foot_geom, sizeof(p->foot_geom));
  memcpy(p->foot_site, foot_site, sizeof(p->foot_site));
  for (int i = 0; i < n; i++) {
    p->env[i].m = model_copy(base);
    p->env[i].d = mj_makeData(base);
    p->env[i].vin = 7.7;
    p->env[i].friction_scale = 1;
    p->env[i].below = -1;
  }
  p->body_mass = malloc(base->nbody * sizeof(double));
  p->body_inertia = malloc(3 * base->nbody * sizeof(double));
  p->body_ipos = malloc(3 * base->nbody * sizeof(double));
  memcpy(p->body_mass, base->body_mass, base->nbody * sizeof(double));
  memcpy(p->body_inertia, base->body_inertia, 3 * base->nbody * sizeof(double));
  memcpy(p->body_ipos, base->body_ipos, 3 * base->nbody * sizeof(double));
  p->base = base;  // Owns the shared meshes.
  return p;
}

// targets: what the joints were last asked for, or NULL if that is where they are.
// params: lag, volts, joint friction scale, foot friction, trunk mass scale, trunk shift xyz, head shift xyz
void pool_reset(Pool* p, const int* ids, int count, const double* qpos, const double* qvel,
                const double* params, int head_body, const double* targets) {
#pragma omp parallel for schedule(dynamic, 8)
  for (int k = 0; k < count; k++) {
    Env* e = p->env + ids[k];
    mjModel* m = e->m;
    const double* a = params + 11 * k;
    e->lag = (int)a[0];
    e->vin = a[1];
    e->friction_scale = a[2];
    for (int f = 0; f < 2; f++) m->geom_friction[3 * p->foot_geom[f]] = a[3];
    int t = p->trunk;
    m->body_mass[t] = p->body_mass[t] * a[4];
    for (int c = 0; c < 3; c++) {
      m->body_inertia[3 * t + c] = p->body_inertia[3 * t + c] * a[4];
      m->body_ipos[3 * t + c] = p->body_ipos[3 * t + c] + a[5 + c];
      m->body_ipos[3 * head_body + c] = p->body_ipos[3 * head_body + c] + a[8 + c];
    }
    mj_setConst(m, e->d);
    mj_resetData(m, e->d);
    memcpy(e->d->qpos, qpos + m->nq * k, m->nq * sizeof(double));
    memcpy(e->d->qvel, qvel + m->nv * k, m->nv * sizeof(double));
    e->head = 0;
    for (int j = 0; j < NJ; j++) {
      e->smooth[j] = targets ? targets[NJ * k + j] : e->d->qpos[p->qadr[j]];
      for (int h = 0; h < MAX_LAG; h++) e->history[h][j] = e->smooth[j];
    }
    mj_forward(m, e->d);
  }
}

// Grip of everything but the feet, which stays 1 unless this is called.
void pool_body_friction(Pool* p, const int* ids, int count, const double* friction) {
  for (int k = 0; k < count; k++) {
    mjModel* m = p->env[ids[k]].m;
    for (int g = 0; g < m->ngeom; g++)  // Parts that can touch the floor have priority 1.
      if (m->geom_priority[g] == 1 && g != p->foot_geom[0] && g != p->foot_geom[1])
        m->geom_friction[3 * g] = friction[k];
  }
}

// values: stiffness, damping, friction loss
void pool_spring(Pool* p, const int* ids, int count, int joint, const double* values) {
  for (int k = 0; k < count; k++) {
    mjModel* m = p->env[ids[k]].m;
    m->jnt_stiffness[joint] = values[3 * k];
    m->dof_damping[m->jnt_dofadr[joint]] = values[3 * k + 1];
    m->dof_frictionloss[m->jnt_dofadr[joint]] = values[3 * k + 2];
  }
}

static double servo_update(const Pool* p, Env* e, const double* target) {
  const Servo* s = &p->servo;
  mjModel* m = e->m;
  mjData* d = e->d;
  double loss_force[64] = {0};
  for (int r = 0; r < d->nefc; r++)
    if (d->efc_type[r] == mjCNSTR_FRICTION_DOF) loss_force[d->efc_id[r]] += d->efc_force[r];
  double power = 0, limit = e->vin * s->kt / s->R;
  for (int j = 0; j < NJ; j++) {
    int v = p->vadr[j];
    double q = d->qpos[p->qadr[j]], dq = d->qvel[v];
    double step = s->max_velocity * m->opt.timestep;
    e->smooth[j] = mju_clip(target[j], e->smooth[j] - step, e->smooth[j] + step);
    double error = e->smooth[j] - q;
    double duty = fabs(error) > s->deadband ? mju_clip(s->gain * error, -1, 1) : 0;
    double torque = s->kt * (e->vin * duty - s->kt * dq) / s->R;
    d->ctrl[j] = mju_clip(torque, -limit, limit);
    power += fabs(d->ctrl[j] * dq);

    double motor = d->qfrc_actuator[v];
    double external = -d->qfrc_bias[v] + d->qfrc_constraint[v] - loss_force[v];
    double stribeck = exp(-pow(fabs(dq / s->dtheta_stribeck), s->alpha));
    double friction = s->friction_base + fabs(external * s->load_external - motor * s->load_motor);
    friction += stribeck * (s->friction_stribeck
                            + fabs(external * s->load_external_stribeck - motor * s->load_motor_stribeck));
    if (sign(external) != sign(motor)) {
      if (fabs(external) < fabs(motor)) friction += stribeck * s->load_external_quad * external * external;
      if (fabs(external) > fabs(motor)) friction += stribeck * s->load_motor_quad * motor * motor;
    }
    m->dof_frictionloss[v] = friction * e->friction_scale;
    m->dof_damping[v] = s->viscous;
  }
  return power;
}

// Give one box of robots ``ids`` other half sizes, such as a narrower beam.
void pool_box(Pool* p, const int* ids, int count, int geom, const double* sizes) {
  for (int k = 0; k < count; k++) {
    mjModel* m = p->env[ids[k]].m;
    const double* s = sizes + 3 * k;
    memcpy(m->geom_size + 3 * geom, s, 3 * sizeof(double));
    memcpy(m->geom_aabb + 6 * geom + 3, s, 3 * sizeof(double));
    m->geom_rbound[geom] = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
  }
}

// Report touches of this part of the world in extra[12]; -1 for none.
void pool_below(Pool* p, int geom) {
  for (int i = 0; i < p->n; i++) p->env[i].below = geom;
}

// near and far edge of each robot's gap in the floor. The floor stays solid; pool_step reports touches.
void pool_gaps(Pool* p, const double* gaps) {
  for (int i = 0; i < p->n; i++) memcpy(p->env[i].gap, gaps + 2 * i, sizeof(p->env[i].gap));
}

// A rope that turns about a level axis across each robot's path, for skipping. It touches nothing:
// pool_step only measures how near it comes. geom: a capsule along y in the world body.
// values (per robot): on, axis x, axis y, axis height, radius, angle, rad/s.
void pool_rope(Pool* p, const int* ids, int count, int geom, double reach, const double* values) {
  p->rope_geom = geom;
  p->rope_reach = reach;
  for (int k = 0; k < count; k++) memcpy(p->env[ids[k]].rope, values + 7 * k, sizeof(p->env[0].rope));
}

// out (per robot): smallest distance in the last control step, angle now.
void pool_rope_read(Pool* p, double* out) {
  for (int i = 0; i < p->n; i++) {
    out[2 * i] = p->env[i].rope_near;
    out[2 * i + 1] = p->env[i].rope[5];
  }
}

// Called after mj_step, whose geom positions belong to the time before the step.
static double rope_distance(const Pool* p, Env* e) {
  const mjModel* m = e->m;
  mjData* d = e->d;
  int rope = p->rope_geom;
  const double* r = e->rope;
  double x = r[1] - r[4] * sin(r[5]), z = r[3] - r[4] * cos(r[5]);
  double reach = p->rope_reach, nearest = reach;
  d->geom_xpos[3 * rope] = x;
  d->geom_xpos[3 * rope + 1] = r[2];
  d->geom_xpos[3 * rope + 2] = z;
  for (int g = 0; g < m->ngeom; g++) {
    if (!m->geom_bodyid[g] || g == rope) continue;
    const double* c = d->geom_xpos + 3 * g;
    double bound = m->geom_rbound[g] + m->geom_size[3 * rope] + reach;
    if (hypot(c[0] - x, c[2] - z) > bound) continue;
    nearest = fmin(nearest, mj_geomDistance(m, d, rope, g, reach, NULL));
  }
  return nearest;
}

// extra (per robot): foot force L R (peak), foot height L R, foot speed L R, touching parts, motor power,
// force of the floor on anything but the feet (peak), how far inside the gap the floor was touched (peak),
// first and last place along x where the floor was touched (1e9 and -1e9 if nowhere),
// force on the part given to pool_below (peak), how far to the left each foot is, L R
void pool_step(Pool* p, const double* targets, double* qpos, double* qvel, double* extra) {
#pragma omp parallel for schedule(dynamic, 8)
  for (int i = 0; i < p->n; i++) {
    Env* e = p->env + i;
    mjModel* m = e->m;
    mjData* d = e->d;
    double* x = extra + 15 * i;
    mju_zero(x, 15);
    x[10] = 1e9;
    x[11] = -1e9;
    e->rope_near = p->rope_reach;
    // Pushes and edits come in through the shared arrays.
    memcpy(d->qpos, qpos + m->nq * i, m->nq * sizeof(double));
    memcpy(d->qvel, qvel + m->nv * i, m->nv * sizeof(double));
    for (int k = 0; k < p->substeps; k++) {
      memcpy(e->history[e->head], targets + NJ * i, sizeof(e->history[0]));
      const double* now = e->history[(e->head + MAX_LAG - e->lag) % MAX_LAG];
      e->head = (e->head + 1) % MAX_LAG;
      x[7] += servo_update(p, e, now) / p->substeps;
      mj_step(m, d);
      if (e->rope[0]) {
        e->rope_near = fmin(e->rope_near, rope_distance(p, e));
        e->rope[5] += e->rope[6] * m->opt.timestep;
      }
      double force[2] = {0, 0}, other = 0;
      for (int c = 0; c < d->ncon; c++) {
        const mjContact* con = d->contact + c;
        if (con->efc_address < 0) continue;
        int b1 = m->geom_bodyid[con->geom1], b2 = m->geom_bodyid[con->geom2];
        if (b1 && b2) {
          if (k == p->substeps - 1) x[6] += 1;
          continue;
        }
        if (p->loose && m->body_rootid[b1 + b2] == p->loose) continue;
        double f[6];
        mj_contactForce(m, d, c, f);
        int foot = 0;
        for (int s = 0; s < 2; s++)
          if (con->geom1 == p->foot_geom[s] || con->geom2 == p->foot_geom[s]) force[s] += f[0], foot = 1;
        if (!foot) other += f[0];
        if (con->geom1 == e->below || con->geom2 == e->below) x[12] = fmax(x[12], f[0]);
        if (f[0] > 0) {
          x[9] = fmax(x[9], fmin(con->pos[0] - e->gap[0], e->gap[1] - con->pos[0]));
          x[10] = fmin(x[10], con->pos[0]);
          x[11] = fmax(x[11], con->pos[0]);
        }
      }
      for (int s = 0; s < 2; s++) x[s] = fmax(x[s], force[s]);
      x[8] = fmax(x[8], other);
    }
    for (int s = 0; s < 2; s++) {
      double v[6];
      mj_objectVelocity(m, d, mjOBJ_SITE, p->foot_site[s], v, 0);
      x[2 + s] = d->site_xpos[3 * p->foot_site[s] + 2];
      x[4 + s] = sqrt(v[3] * v[3] + v[4] * v[4]);
      x[13 + s] = d->site_xpos[3 * p->foot_site[s] + 1];
    }
    memcpy(qpos + m->nq * i, d->qpos, m->nq * sizeof(double));
    memcpy(qvel + m->nv * i, d->qvel, m->nv * sizeof(double));
  }
}

void pool_free(Pool* p) {
  for (int i = 0; i < p->n; i++) {
    mj_deleteData(p->env[i].d);
    model_free(p->env[i].m);
  }
  mj_deleteModel(p->base);
  free(p->env); free(p->body_mass); free(p->body_inertia); free(p->body_ipos); free(p);
}

// A loose object in the scene, such as a ball: the floor's force on it is left out of ``extra``.
void pool_loose(Pool* p, int body) { p->loose = p->base->body_rootid[body]; }
// Grip of chosen parts, such as wheels: one value for each robot in ids.
void pool_geom_friction(Pool* p, const int* ids, int count, const int* geoms, int ngeom, const double* friction) {
  for (int k = 0; k < count; k++) {
    mjModel* m = p->env[ids[k]].m;
    for (int g = 0; g < ngeom; g++) m->geom_friction[3 * geoms[g]] = friction[k];
  }
}

// Height of the highest point of each robot, metres. Only counts parts made of meshes, which is all of the duck.
void pool_tops(Pool* p, double* tops) {
#pragma omp parallel for schedule(dynamic, 8)
  for (int i = 0; i < p->n; i++) {
    const mjModel* m = p->env[i].m;
    const mjData* d = p->env[i].d;
    double top = -1e9;
    for (int g = 0; g < m->ngeom; g++) {
      if (!m->geom_bodyid[g] || m->geom_type[g] != mjGEOM_MESH) continue;
      double z = d->geom_xpos[3 * g + 2];
      if (z + m->geom_rbound[g] <= top) continue;
      const double* r = d->geom_xmat + 9 * g + 6;
      const float* v = m->mesh_vert + 3 * m->mesh_vertadr[m->geom_dataid[g]];
      for (int k = 0; k < m->mesh_vertnum[m->geom_dataid[g]]; k++, v += 3)
        top = fmax(top, z + r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    }
    tops[i] = top;
  }
}
