import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { predictMad } from '../inference';
import { computeTreeShap } from '../treeshap';
import type { ModelArtifact } from '../types';
import { computeTsavaMad } from '../../tco/calculator';

const artifactPath = resolve(process.cwd(), 'public/data/model_artifact.json');
const artifact: ModelArtifact = JSON.parse(readFileSync(artifactPath, 'utf8'));

describe('TypeScript vs Python Parity & TCO Rules', () => {
  it('reproduces Python predictMad on all 10 parity_samples within < 5 MAD and < 1e-4 relative error', () => {
    expect(artifact.parity_samples.length).toBe(10);

    let maxAbsMadErr = 0;
    let maxRelErr = 0;

    for (const sample of artifact.parity_samples) {
      const tsPredMad = predictMad(sample.input, artifact);
      const absErr = Math.abs(tsPredMad - sample.python_pred_mad);
      const relErr = absErr / Math.max(sample.python_pred_mad, 1);

      maxAbsMadErr = Math.max(maxAbsMadErr, absErr);
      maxRelErr = Math.max(maxRelErr, relErr);

      expect(absErr).toBeLessThan(5);
      expect(relErr).toBeLessThan(1e-4);
    }

    console.info(
      `[Parity] Max abs MAD err = ${maxAbsMadErr.toFixed(4)} MAD | Max rel err = ${maxRelErr.toExponential(3)}`
    );
  });

  it('reproduces Python TreeSHAP group values within < 1e-4 and satisfies SHAP additivity', () => {
    let maxGroupDiff = 0;

    for (const sample of artifact.parity_samples) {
      const shap = computeTreeShap(sample.input, artifact);

      // Expected value parity
      expect(Math.abs(shap.expectedValueLog - sample.shap_expected_value)).toBeLessThan(1e-4);

      // Group-by-group SHAP parity
      for (const [group, pyVal] of Object.entries(sample.shap_groups_log)) {
        const tsVal = shap.shapGroupsLog[group] ?? 0;
        const diff = Math.abs(tsVal - pyVal);
        maxGroupDiff = Math.max(maxGroupDiff, diff);
        expect(diff).toBeLessThan(1e-4);
      }

      // Additivity in log space and MAD space
      const sumLog = Object.values(shap.shapGroupsLog).reduce((acc, v) => acc + v, 0);
      expect(Math.abs(shap.expectedValueLog + sumLog - shap.predictedLog)).toBeLessThan(1e-4);

      const sumMad = Object.values(shap.shapGroupsMad).reduce((acc, v) => acc + v, 0);
      expect(Math.abs(shap.expectedValueMad + sumMad - shap.predictedMad)).toBeLessThan(1e-2);
    }

    console.info(`[TreeSHAP Parity] Max group diff = ${maxGroupDiff.toExponential(3)} log-units`);
  });

  it('executes predictMad + computeTreeShap in < 50 ms per vehicle', () => {
    const start = performance.now();
    for (const sample of artifact.parity_samples) {
      predictMad(sample.input, artifact);
      computeTreeShap(sample.input, artifact);
    }
    const avgMs = (performance.now() - start) / artifact.parity_samples.length;

    console.info(`[Latency] Average predict + TreeSHAP per vehicle = ${avgMs.toFixed(2)} ms`);
    expect(avgMs).toBeLessThan(50);
  });

  it('computes exact Moroccan TSAVA 2026 tax across all fuel types and CV brackets', () => {
    // Hybride & Électrique = 0
    expect(computeTsavaMad(6, 'Hybride')).toBe(0);
    expect(computeTsavaMad(10, 'Hybride')).toBe(0);
    expect(computeTsavaMad(12, 'Électrique')).toBe(0);

    // Essence
    expect(computeTsavaMad(6, 'Essence')).toBe(350);
    expect(computeTsavaMad(7, 'Essence')).toBe(350);
    expect(computeTsavaMad(8, 'Essence')).toBe(650);
    expect(computeTsavaMad(10, 'Essence')).toBe(650);
    expect(computeTsavaMad(11, 'Essence')).toBe(3000);
    expect(computeTsavaMad(14, 'Essence')).toBe(3000);
    expect(computeTsavaMad(15, 'Essence')).toBe(8000);

    // Diesel
    expect(computeTsavaMad(6, 'Diesel')).toBe(700);
    expect(computeTsavaMad(7, 'Diesel')).toBe(700);
    expect(computeTsavaMad(8, 'Diesel')).toBe(1500);
    expect(computeTsavaMad(10, 'Diesel')).toBe(1500);
    expect(computeTsavaMad(11, 'Diesel')).toBe(6000);
    expect(computeTsavaMad(14, 'Diesel')).toBe(6000);
    expect(computeTsavaMad(15, 'Diesel')).toBe(20000);
  });
});
