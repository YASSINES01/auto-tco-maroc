import { copyFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const webAppRoot = resolve(__dirname, '..');

const sourcePath = resolve(webAppRoot, '../ml-pipeline/artifacts/model_artifact.json');
const targetPath = resolve(webAppRoot, 'public/data/model_artifact.json');

if (existsSync(sourcePath)) {
  mkdirSync(dirname(targetPath), { recursive: true });
  copyFileSync(sourcePath, targetPath);
  const sizeKb = (statSync(targetPath).size / 1024).toFixed(1);
  console.log(`[sync-artifact] Synced model_artifact.json (${sizeKb} KB) -> public/data/model_artifact.json`);
  process.exit(0);
}

if (existsSync(targetPath)) {
  const sizeKb = (statSync(targetPath).size / 1024).toFixed(1);
  console.log(
    `[sync-artifact] Source artifact absent (${sourcePath}); keeping existing public/data/model_artifact.json (${sizeKb} KB).`
  );
  process.exit(0);
}

console.error(
  `[sync-artifact] Neither source (${sourcePath}) nor fallback (${targetPath}) artifact exists.`
);
process.exit(1);
