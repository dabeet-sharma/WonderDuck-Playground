// Runs a network from demo/assets/networks: a list of steps over rows of numbers.
// demo/export_networks.py writes the files; demo/tests/networks.mjs checks them.

const elu = (x) => (x > 0 ? x : Math.expm1(x));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const pairwise = (f) => (a, b) => {
  const out = new Float32Array(Math.max(a.length, b.length));
  for (let i = 0; i < out.length; i++) out[i] = f(a.length === 1 ? a[0] : a[i], b.length === 1 ? b[0] : b[i]);
  return out;
};
// A matrix of `rows` rows times a column.
function times(matrix, x, rows, out, add = false) {
  const width = x.length;
  for (let row = 0, w = 0; row < rows; row++) {
    let sum = add ? out[row] : 0;
    for (let i = 0; i < width; i++) sum += matrix[w++] * x[i];
    out[row] = sum;
  }
  return out;
}

const STEPS = {
  sub: pairwise((a, b) => a - b),
  div: pairwise((a, b) => a / b),
  add: pairwise((a, b) => a + b),
  mul: pairwise((a, b) => a * b),
  elu: (x) => x.map(elu),
  relu: (x) => x.map((value) => Math.max(value, 0)),
  clip: (x, step) => x.map((value) => Math.min(step.high, Math.max(step.low, value))),
  slice: (x, step) => x.subarray(step.from, step.to),
  gather: (x, step) => Float32Array.from(step.order, (i) => x[i]),
  concat: (...parts) => {
    parts.splice(-2);
    const out = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
    parts.reduce((at, part) => (out.set(part, at), at + part.length), 0);
    return out;
  },
  layer: (x, weight, bias) => times(weight, x, bias.length, Float32Array.from(bias), true),
  // A row times a matrix with one row for each input.
  matmul: (x, matrix) => {
    const width = matrix.length / x.length, out = new Float32Array(width);
    for (let i = 0; i < x.length; i++) for (let j = 0; j < width; j++) out[j] += x[i] * matrix[i * width + j];
    return out;
  },
  // A long short-term memory cell, which keeps two rows of numbers from step to step.
  memory(x, fromInput, fromMemory, offsets, step, net) {
    const n = step.size, gates = times(fromInput, x, 4 * n, Float32Array.from(offsets), true);
    times(fromMemory, net.short, 4 * n, gates, true);
    for (let i = 0; i < n; i++) {
      const keep = sigmoid(gates[2 * n + i]), take = sigmoid(gates[i]), show = sigmoid(gates[n + i]);
      net.long[i] = keep * net.long[i] + take * Math.tanh(gates[3 * n + i]);
      net.short[i] = show * Math.tanh(net.long[i]);
    }
    return net.short;
  },
};

export class Network {
  // `file` is an ArrayBuffer with one network.
  constructor(file) {
    const length = new DataView(file).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(file, 4, length)));
    const values = new Float32Array(file, 4 + length);
    this.steps = head.steps;
    this.answer = head.answer;
    this.examples = head.examples;
    this.reference = head.reference;   // the pose that joint angles and actions are counted from
    this.clip = head.clip;             // whether targets are kept inside the joints' travel
    this.numbers = {};
    for (const [name, [at, ...shape]] of Object.entries(head.numbers))
      this.numbers[name] = values.subarray(at, at + shape.reduce((a, b) => a * b, 1));
    const memory = this.steps.find((step) => step.do === 'memory');
    this.short = new Float32Array(memory?.size ?? 0);
    this.long = new Float32Array(memory?.size ?? 0);
  }

  // Forget what came before. Only networks with a memory have anything to forget.
  reset() { this.short.fill(0); this.long.fill(0); }

  act(observation) {
    const seen = { ...this.numbers, obs: observation };
    for (const step of this.steps) seen[step.out] = STEPS[step.do](...step.in.map((name) => seen[name]), step, this);
    return seen[this.answer];
  }
}
