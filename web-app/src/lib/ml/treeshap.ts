import { encodeVehicle, predictLog } from './inference';
import type { FlatTree, ModelArtifact, VehicleInput } from './types';

interface PathElement {
  d: number;
  z: number;
  o: number;
  w: number;
}

export interface ShapContribution {
  group: string;
  logImpact: number;
  madImpact: number;
  sharePct: number;
}

export interface TreeShapExplanation {
  expectedValueLog: number;
  predictedLog: number;
  expectedValueMad: number;
  predictedMad: number;
  shapGroupsLog: Record<string, number>;
  shapGroupsMad: Record<string, number>;
  contributions: ShapContribution[];
}

function extendPath(m: PathElement[], pZ: number, pO: number, pI: number): PathElement[] {
  const n = m.length;
  const next: PathElement[] = new Array(n + 1);
  for (let i = 0; i < n; i++) {
    next[i] = { d: m[i].d, z: m[i].z, o: m[i].o, w: 0 };
  }
  next[n] = { d: pI, z: pZ, o: pO, w: n === 0 ? 1 : 0 };

  for (let i = n - 1; i >= 0; i--) {
    next[i + 1].w += (pO * m[i].w * (i + 1)) / (n + 1);
    next[i].w = (pZ * m[i].w * (n - i)) / (n + 1);
  }
  return next;
}

function unwindPath(m: PathElement[], removeIdx: number): PathElement[] {
  const nSub = m.length - 1;
  const iZ = m[removeIdx].z;
  const iO = m[removeIdx].o;

  const out: PathElement[] = new Array(nSub);
  let cursor = 0;
  for (let idx = 0; idx < m.length; idx++) {
    if (idx !== removeIdx) {
      out[cursor++] = { d: m[idx].d, z: m[idx].z, o: m[idx].o, w: 0 };
    }
  }

  let rem = m[nSub].w;
  if (iO !== 0) {
    for (let k = nSub - 1; k >= 0; k--) {
      const dK = (rem * (nSub + 1)) / ((k + 1) * iO);
      out[k].w = dK;
      rem = m[k].w - (dK * iZ * (nSub - k)) / (nSub + 1);
    }
  } else {
    for (let k = nSub - 1; k >= 0; k--) {
      out[k].w = (m[k].w * (nSub + 1)) / (iZ * (nSub - k));
    }
  }

  return out;
}

function computeSingleTreeShap(
  tree: FlatTree,
  x: ArrayLike<number>,
  splitOp: '<' | '<=',
  phi: Float64Array
): void {
  const { feature, threshold, left, right, value, cover } = tree;

  function recurse(j: number, m: PathElement[], pZ: number, pO: number, pI: number): void {
    const ext = extendPath(m, pZ, pO, pI);
    const f = feature[j];

    if (f < 0) {
      const leafVal = value[j];
      for (let i = 1; i < ext.length; i++) {
        const unwound = unwindPath(ext, i);
        let wSum = 0;
        for (let k = 0; k < unwound.length; k++) {
          wSum += unwound[k].w;
        }
        phi[ext[i].d] += wSum * (ext[i].o - ext[i].z) * leafVal;
      }
      return;
    }

    const goLeft = splitOp === '<' ? x[f] < threshold[j] : x[f] <= threshold[j];
    const hotChild = goLeft ? left[j] : right[j];
    const coldChild = goLeft ? right[j] : left[j];

    let iZ = 1;
    let iO = 1;
    let mTrimmed = ext;
    for (let idx = 1; idx < ext.length; idx++) {
      if (ext[idx].d === f) {
        iZ = ext[idx].z;
        iO = ext[idx].o;
        mTrimmed = unwindPath(ext, idx);
        break;
      }
    }

    const cTot = cover[j] || 1;
    recurse(hotChild, mTrimmed, (iZ * cover[hotChild]) / cTot, iO, f);
    recurse(coldChild, mTrimmed, (iZ * cover[coldChild]) / cTot, 0, f);
  }

  recurse(0, [], 1, 1, -1);
}

/**
 * Execute exact path-dependent TreeSHAP in pure TypeScript on `model_artifact.json`.
 */
export function computeTreeShap(input: VehicleInput, artifact: ModelArtifact): TreeShapExplanation {
  const { preprocessing, trees, base_score } = artifact;
  const splitOp: '<' | '<=' =
    artifact.split_operator ?? (artifact.model_type === 'xgboost' ? '<' : '<=');

  const x = encodeVehicle(input, preprocessing);
  const phi = new Float64Array(preprocessing.n_features);

  let expectedValueLog = base_score;
  for (let i = 0; i < trees.length; i++) {
    expectedValueLog += trees[i].value[0];
    computeSingleTreeShap(trees[i], x, splitOp, phi);
  }

  const predictedLog = predictLog(x, artifact);
  const expectedValueMad = Math.expm1(expectedValueLog);
  const predictedMad = Math.expm1(predictedLog);

  // Aggregate feature SHAP values by business group
  const shapGroupsLog: Record<string, number> = {};
  const featureNames = preprocessing.feature_names;
  const featureGroups = preprocessing.feature_groups;

  for (let i = 0; i < featureNames.length; i++) {
    const group = featureGroups[featureNames[i]];
    shapGroupsLog[group] = (shapGroupsLog[group] ?? 0) + phi[i];
  }

  // Exact proportional allocation of (predictedMad - expectedValueMad)
  const sumShapLog = Object.values(shapGroupsLog).reduce((acc, v) => acc + v, 0);
  const totalDeltaMad = predictedMad - expectedValueMad;
  const madPerLogUnit = Math.abs(sumShapLog) > 1e-9 ? totalDeltaMad / sumShapLog : 0;

  const shapGroupsMad: Record<string, number> = {};
  let totalAbsMad = 0;
  for (const [group, logVal] of Object.entries(shapGroupsLog)) {
    const madVal = logVal * madPerLogUnit;
    shapGroupsMad[group] = madVal;
    totalAbsMad += Math.abs(madVal);
  }

  const contributions: ShapContribution[] = Object.entries(shapGroupsLog)
    .map(([group, logImpact]) => {
      const madImpact = shapGroupsMad[group];
      return {
        group,
        logImpact,
        madImpact,
        sharePct: totalAbsMad > 0 ? (Math.abs(madImpact) / totalAbsMad) * 100 : 0,
      };
    })
    .sort((a, b) => Math.abs(b.madImpact) - Math.abs(a.madImpact));

  return {
    expectedValueLog,
    predictedLog,
    expectedValueMad,
    predictedMad,
    shapGroupsLog,
    shapGroupsMad,
    contributions,
  };
}
