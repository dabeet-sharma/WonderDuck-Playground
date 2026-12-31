// Put the page together in demo/site, ready for any static web host.
//   npm ci && node build.mjs            compressed engine, for hosts such as GitHub Pages
//   node build.mjs --plain              for hosts that refuse .gz and .bin files
import { cp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';

const here = (path) => new URL(path, import.meta.url), plain = process.argv.includes('--plain');
await rm(here('site'), { recursive: true, force: true });
await mkdir(here('site/vendor/'), { recursive: true });
await mkdir(here('site/data/'), { recursive: true });
for (const path of ['index.html', 'style.css', 'src', 'pictures']) await cp(here(path), here(`site/${path}`), { recursive: true });
for (const file of ['three.module.min.js', 'three.core.min.js'])
  await cp(here(`node_modules/three/build/${file}`), here(`site/vendor/${file}`));
await cp(here('node_modules/three/LICENSE'), here('site/vendor/three-license.txt'));
// From MuJoCo 3.10.0; its web package comes without them.
await cp(here('licenses'), here('site/vendor'), { recursive: true });
await cp(here('node_modules/@mujoco/mujoco/mujoco.js'), here('site/vendor/mujoco.js'));

const files = [];
async function add(name, source, file, part = 'duck') {
  const content = await readFile(here(source)), gzip = !plain && !file.endsWith('.mp3');
  const base64 = plain && file.endsWith('.bin');
  const url = `data/${file}${gzip ? '.gz' : base64 ? '.json' : ''}`;
  const data = gzip ? gzipSync(content, { level: 9 }) : base64 ? Buffer.from(JSON.stringify(content.toString('base64'))) : content;
  await writeFile(here(`site/${url}`), data);
  files.push({ name, part, url, bytes: data.length, gzip, base64 });
}
await add('engine', 'node_modules/@mujoco/mujoco/mujoco.wasm', 'mujoco.wasm');
await add('scene', 'assets/scene.xml', 'scene.xml');
await add('robot', 'assets/robot.json', 'robot.json');
// One network a file: the page fetches the two it starts with, and the others when a skill needs them.
for (const file of (await readdir(here('assets/networks'))).sort()) {
  const name = file.replace('.bin', '');
  await add(`net-${name}`, `assets/networks/${file}`, `net-${file}`, ['stand', 'walk'].includes(name) ? 'duck' : `net-${name}`);
}
await add('shell', 'assets/shell.json', 'shell.json');
await add('shellData', 'assets/shell.bin', 'shell.bin');
for (const [name, file] of [['raceScene', 'race.xml'], ['race', 'race.json'], ['kart', 'kart.json'], ['kartData', 'kart.bin']])
  await add(name, `assets/${file}`, file, 'race');
// Each of these is downloaded only by people who open that skill.
for (const skill of ['swing', 'bicycle', 'skateboard', 'skating', 'jump-rope', 'limbo', 'long-jump', 'pogo-stick', 'basketball', 'stairs', 'balance-beam'])
  for (const [name, file] of [['scene', '.xml'], ['settings', '.json'], ['look', '-look.json'], ['lookData', '-look.bin']])
    await add(name, `assets/${skill}${file}`, skill + file, skill);
for (const file of (await readdir(here('assets/sounds'))).sort())
  await add(file.replace('.mp3', ''), `assets/sounds/${file}`, file);
await writeFile(here('site/files.json'), JSON.stringify(files, null, 1));
console.log(`demo/site: ${(files.reduce((sum, file) => sum + file.bytes, 0) / 1e6).toFixed(1)} MB of data`);
