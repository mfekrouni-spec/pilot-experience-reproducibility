#!/usr/bin/env python3
"""Exploratory reviewer follow-up with clustered uncertainty and complete controls.

Old engines and results are immutable inputs. `run` is the only recorded-data
execution command. `check` is read-only; `self-test` uses synthetic data only.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

VERSION = '1.0.0'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXTENSION = ROOT / 'expertise_1000h_late_fusion_sensor_ablation/pilot_expertise_sensor_ablation.py'
EXTENSION_SHA = '9374c0088e8c64ac4db0f35f614ebba1cdd15b8227ec05ea3786c8621b41179c'
if hashlib.sha256(EXTENSION.read_bytes()).hexdigest() != EXTENSION_SHA:
    raise RuntimeError('The audited ablation engine changed; refusing to mix protocols.')
_spec = importlib.util.spec_from_file_location('_audited_ablation_v100', EXTENSION)
ext = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ext
_spec.loader.exec_module(ext)
core = ext.core
require, log = ext.require, ext.log
DEFAULT_PARENT = ext.DEFAULT_PARENT
DEFAULT_ABLATION = ext.DEFAULT_OUTPUT
DEFAULT_OUTPUT = HERE / 'results_revision_v1'
MASKS = [()] + [(m,) for m in range(9)] + list(itertools.combinations(range(9), 2))
AVAILABLE = np.array([[m not in mask for m in range(9)] for mask in MASKS])
MISSING = ~AVAILABLE
BASE_METHODS = ('joint_nsga2', 'weight_only', 'joint_random', 'pca_only',
                'late_no_pca_equal', 'late_pca95_equal')
PERFORMANCE = ('complete', 'single_mean', 'single_worst', 'pair_mean', 'pair_worst',
               'active_single_mean', 'active_pair_mean')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def plan_for(y, cfg, seed):
    """New shuffled run-stratified splits, with feasibility checked at every level."""
    plan = []
    for fold, (train, test) in enumerate(core.stratified_indices(y, cfg['outer_folds'], seed), 1):
        inner = []
        for a, b in core.stratified_indices(y[train], cfg['inner_folds'], seed + 1000 * fold):
            for c, _ in core.stratified_indices(y[train[a]], cfg['calibration_folds'], 0):
                core.stratified_indices(y[train[a[c]]], cfg['tuning_folds'], 0)
            inner.append(dict(train=train[a].tolist(), validation=train[b].tolist()))
        plan.append(dict(fold=fold, train=train.tolist(), test=test.tolist(), inner=inner))
    require(sorted(x for p in plan for x in p['test']) == list(range(len(y))), 'Invalid outer coverage.')
    return plan


def all_scores(p, weights):
    """All 46 declared availability masks. Equal-weight fallback matches old code."""
    p, weights = np.asarray(p, float), np.asarray(weights, float)
    require(p.shape[1] == 9 and weights.shape == (9,), 'Fusion shape mismatch.')
    require(np.isfinite(p).all() and np.isfinite(weights).all() and (weights >= 0).all(), 'Bad fusion input.')
    effective = AVAILABLE * weights
    sums = effective.sum(axis=1)
    zero = sums == 0
    effective[zero] = AVAILABLE[zero] / AVAILABLE[zero].sum(axis=1, keepdims=True)
    effective[~zero] /= sums[~zero, None]
    return np.clip(p @ effective.T, 0, 1)


def balanced(y, predictions):
    return .5 * (np.mean(predictions[y == 1], axis=0) + np.mean(1 - predictions[y == 0], axis=0))


def subset_candidates(p, y, dense_weights, budgets, seed, random_per_subset, tolerance):
    """Same candidate pool for accuracy and robustness selectors at each fixed k.

    Every subset is enumerated. We test equal weights, repaired restricted dense
    weights, and a fixed number of Dirichlet proposals. No outer inputs accepted.
    """
    rng = np.random.default_rng(seed)
    candidates = []
    for k in budgets:
        for active in itertools.combinations(range(9), k):
            variants = [np.ones(k), np.maximum(np.asarray(dense_weights)[list(active)], 1e-6)]
            variants.extend(rng.dirichlet(np.ones(k), size=random_per_subset))
            for v in variants:
                w = np.zeros(9); w[list(active)] = v / np.sum(v)
                q = all_scores(p, w)
                ba = balanced(y, q >= .5)
                clipped = np.clip(q[:, 0], 1e-12, 1-1e-12)
                loss = float(-np.mean(y * np.log(clipped) + (1-y) * np.log1p(-clipped)))
                candidates.append(dict(active=list(active), k=k, settings=[4]*9, weights=w.tolist(),
                    balanced_accuracy=float(ba[0]), single_worst=float(ba[1:10].min()),
                    pair_worst=float(ba[10:].min()), log_loss=loss,
                    key=core.digest(w.tolist())))
    selected = {}
    for k in budgets:
        pool = [c for c in candidates if c['k'] == k]
        best = min(pool, key=lambda c: (-c['balanced_accuracy'], c['log_loss'], c['key']))
        eligible = [c for c in pool if c['balanced_accuracy'] >= best['balanced_accuracy'] - tolerance - 1e-12]
        robust = min(eligible, key=lambda c: (-c['pair_worst'], -c['single_worst'],
                                              -c['balanced_accuracy'], c['log_loss'], c['key']))
        selected[f'subset_accuracy_k{k}'] = best
        selected[f'subset_robust_k{k}'] = robust
    return dict(selected=selected, candidates=candidates, seed=seed,
                proposals=len(candidates), tolerance=tolerance,
                rule='maximize worst-pair inner BA within tolerance of best complete inner BA at each fixed k')


class ClusterBootstrap:
    """Paired, class-stratified resampling of whole pilots; fitted scores stay fixed."""
    def __init__(self, metadata, draws, seed):
        self.y = metadata.y.to_numpy(int)
        self.subjects, self.index = np.unique(metadata.Subject.to_numpy(), return_inverse=True)
        self.n = np.bincount(self.index)
        labels = []
        for i in range(len(self.subjects)):
            ys = np.unique(self.y[self.index == i])
            require(len(ys) == 1, 'A pilot has inconsistent experience labels.')
            labels.append(ys[0])
        self.labels = np.array(labels)
        rng = np.random.default_rng(seed)
        self.w = np.zeros((draws, len(labels)))
        for cls in (0, 1):
            ids = np.flatnonzero(self.labels == cls)
            require(len(ids) >= 2, 'Need at least two pilots in each class.')
            self.w[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
        self.den = {cls: self.w[:, self.labels == cls] @ self.n[self.labels == cls] for cls in (0, 1)}

    def ba(self, hit):
        hit = np.asarray(hit, float)
        if hit.ndim == 1: hit = hit[:, None]
        require(len(hit) == len(self.y) and np.isfinite(hit).all(), 'Bootstrap row mismatch.')
        sums = np.zeros((len(self.subjects), hit.shape[1]))
        np.add.at(sums, self.index, hit)
        point = .5 * (hit[self.y == 0].mean(axis=0) + hit[self.y == 1].mean(axis=0))
        boot = sum(.5 * (self.w[:, self.labels == cls] @ sums[self.labels == cls]) / self.den[cls][:, None] for cls in (0, 1))
        return point, boot


def intervals(records, bootstrap_vectors, group):
    """Marginal percentile CI plus joint centered maximum-deviation bands."""
    if not records: return []
    boot = np.column_stack(bootstrap_vectors)
    point = np.array([r['estimate_pp'] / 100 for r in records])
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    radius = float(np.quantile(np.max(np.abs(boot - point), axis=1), .95))
    for i, r in enumerate(records):
        r.update(ci95_low_pp=100*lo[i], ci95_high_pp=100*hi[i],
                 simultaneous95_low_pp=100*(point[i]-radius),
                 simultaneous95_high_pp=100*(point[i]+radius),
                 interval_family=group, contrasts_in_family=len(records),
                 uncertainty_scope='conditional on fitted cross-validation predictions; whole-pilot paired bootstrap',
                 simultaneous_method='approximate centered bootstrap maximum absolute deviation')
    return records


def transitions(metadata, reference, alternative):
    y = metadata.y.to_numpy(int)
    before, after = reference == y, alternative == y
    result = {}
    for cls, name in [(1, 'expert'), (0, 'novice')]:
        corrected = (y == cls) & ~before & after
        harmed = (y == cls) & before & ~after
        result[name+'_corrected_runs'] = int(corrected.sum())
        result[name+'_harmed_runs'] = int(harmed.sum())
        result[name+'_changed_pilots'] = int(metadata.loc[corrected | harmed, 'Subject'].nunique())
    result['changed_runs'] = int(np.sum(before != after))
    result['changed_pilots'] = int(metadata.loc[before != after, 'Subject'].nunique())
    return result


class Sources:
    def __init__(self, parent_path, ablation_path):
        self.parent = ext.Parent(parent_path)
        self.ablation_path = Path(ablation_path).resolve()
        self.ablation_manifest = load_json(self.ablation_path / 'manifest.json')
        require(self.ablation_manifest['parent_identity'] == self.parent.manifest['identity'], 'Ablation parent mismatch.')
        core.verify_completed(self.ablation_path, self.ablation_manifest['identity'])
        self.extra = {}
        for keys, block in ext.read_csv(self.ablation_path / 'used_branch_predictions.csv').groupby(['family', 'fold', 'modality_index', 'setting_index']):
            b = block.drop_duplicates('row_id').set_index('row_id')
            self.extra[tuple(keys)] = b
        self.metadata = self.parent.assignments.sort_values('row_id').reset_index(drop=True)
        require(np.array_equal(self.metadata.row_id, np.arange(len(self.metadata))), 'Expected contiguous row identifiers.')
        self.y = self.metadata.y.to_numpy(int)
        self.data = None

    def recorded_data(self):
        if self.data is None:
            m = self.parent.manifest
            if m['cohort'] != 'synthetic':
                require(core.sha256(m['source']) == m['source_sha256'], 'Input workbook changed since the original run.')
            self.data = self.parent.load_data()
        return self.data

    def old_branch(self, family, fold, modality, setting, test):
        result = self.parent.branch(family, fold, modality, setting, test)
        if result is not None: return result
        key = (family, fold, modality, setting)
        if key not in self.extra: return None
        g = self.extra[key]
        require(set(g.index) == set(test), 'Ablation branch row mismatch.')
        return dict(probabilities=g.loc[test, 'probability'].to_numpy(float), components=int(g.components.iloc[0]))

    def fitted_checkpoint(self, key):
        for folder, identity in [(self.parent.folder, self.parent.manifest['identity']),
                                 (self.ablation_path, self.ablation_manifest['identity'])]:
            token = core.digest(dict(identity=identity, kind='branch', key=key))
            path = folder / 'stages' / ('branch_' + token[:24] + '.joblib')
            receipt = path.with_suffix('.json')
            if receipt.exists():
                r = load_json(receipt)
                require(r['token'] == token and core.sha256(path) == r['sha256'], 'Branch checkpoint integrity mismatch.')
                return joblib.load(path)
        return None


class FoldContext:
    def __init__(self, sources, store, repeat, plan, family, cfg):
        self.sources, self.store, self.repeat, self.plan = sources, store, repeat, plan
        self.family, self.cfg = family, cfg
        self.fold = plan['fold']
        self.train, self.test = np.array(plan['train']), np.array(plan['test'])
        self.cache = {}

    def library(self):
        if self.repeat == 0:
            return self.sources.parent.library(self.fold, self.family)
        key = dict(repeat=self.repeat, fold=self.fold, family=self.family)
        def compute():
            _, X, y, columns, _ = self.sources.recorded_data()
            positions = {int(row): i for i, row in enumerate(self.train)}
            p = np.full((len(self.train), 9, 5), np.nan)
            dimensions = np.zeros((9, 5, self.cfg['inner_folds']))
            for m, modality in enumerate(core.MODALITIES):
                for s, setting in enumerate(core.PCA_SETTINGS):
                    for inner, split in enumerate(self.plan['inner']):
                        a, b = np.array(split['train']), np.array(split['validation'])
                        require(not set(a) & (set(b) | set(self.test)), 'Inner leakage.')
                        features = columns[modality]
                        result = core.calibrated_branch(X[np.ix_(a, features)], y[a], a,
                            X[np.ix_(b, features)], b, self.family, setting, self.cfg,
                            core.seed_for(self.cfg['seed'], self.fold, self.family, m, s, 'library', inner),
                            self.store, f'repeat{self.repeat}/outer{self.fold}/{self.family}/mod{m}/setting{s}/inner{inner}')
                        ext.audit_new_branch(result, a.tolist(), b.tolist())
                        p[[positions[int(i)] for i in b], m, s] = result['probabilities']
                        dimensions[m, s, inner] = result['components']
                log(f'repeat {self.repeat+1}, fold {self.fold}, {self.family}: library {modality} complete')
            require(np.isfinite(p).all(), 'Incomplete repeated-CV library.')
            return dict(row_ids=self.train, labels=y[self.train], probabilities=p, dimensions=dimensions)
        return self.store.get('repeat_library', key, compute)

    def branch(self, m, s, fitted=False):
        key_id = m, s
        if key_id not in self.cache and self.repeat == 0:
            result = self.sources.old_branch(self.family, self.fold, m, s, self.test)
            if result is not None: self.cache[key_id] = result
        if key_id in self.cache and (not fitted or 'fitted' in self.cache[key_id]):
            return self.cache[key_id]
        prefix = '' if self.repeat == 0 else f'repeat{self.repeat}/'
        context = f'{prefix}outer{self.fold}/{self.family}/mod{m}/setting{s}/outer_refit'
        seed = core.seed_for(self.cfg['seed'], self.fold, self.family, m, s, 'outer')
        key = dict(context=context, rows=self.train, prediction_rows=self.test,
                   family=self.family, setting=core.PCA_SETTINGS[s], seed=seed)
        result = self.sources.fitted_checkpoint(key) if self.repeat == 0 else None
        if result is None:
            _, X, y, columns, _ = self.sources.recorded_data()
            features = columns[core.MODALITIES[m]]
            log(f'repeat {self.repeat+1}, fold {self.fold}, {self.family}: fit/reuse outer {core.MODALITIES[m]}, setting {s}')
            result = core.calibrated_branch(X[np.ix_(self.train, features)], y[self.train], self.train,
                X[np.ix_(self.test, features)], self.test, self.family, core.PCA_SETTINGS[s],
                self.cfg, seed, self.store, context)
            ext.audit_new_branch(result, self.train.tolist(), self.test.tolist())
        require(result['rows'] == self.train.tolist() and result['prediction_rows'] == self.test.tolist(), 'Outer branch membership mismatch.')
        if key_id in self.cache:
            require(np.allclose(result['probabilities'], self.cache[key_id]['probabilities'], atol=2e-12, rtol=0), 'Fitted checkpoint disagrees with saved probabilities.')
        self.cache[key_id] = dict(probabilities=result['probabilities'], components=result['components'], fitted=result['fitted'])
        return self.cache[key_id]


def select_models(ctx, library, search_seed, args):
    key = dict(repeat=ctx.repeat, fold=ctx.fold, family=ctx.family, search_seed=search_seed)
    def compute():
        y, p = library['labels'], library['probabilities']
        counts = library['dimensions'].mean(axis=2)
        original = ctx.repeat == 0 and search_seed == 0
        searches, selections, thresholds, omissions = {}, {}, {}, []
        if original:
            locked = ctx.sources.parent.selection(ctx.fold, ctx.family)
            selections = {m: locked['selections'][m] for m in BASE_METHODS}
            thresholds = {m: locked['thresholds'][m]['threshold'] for m in BASE_METHODS}
        else:
            for mode, name in [('joint', 'joint_nsga2'), ('weight_only', 'weight_only'),
                               ('pca_only', 'pca_only'), ('random', 'joint_random')]:
                search = ext.run_optimizer(y, p, counts, mode,
                    core.seed_for(args.seed, ctx.repeat, ctx.fold, ctx.family, search_seed, mode),
                    ctx.cfg['population'], ctx.cfg['generations'],
                    target_unique=searches['joint_nsga2']['budget']['unique'] if mode == 'random' else None,
                    tolerance=ctx.cfg['tolerance'])
                searches[name], selections[name] = search, search['selected']
            selections['late_no_pca_equal'] = dict(settings=[4]*9, weights=[1/9]*9)
            selections['late_pca95_equal'] = dict(settings=[3]*9, weights=[1/9]*9)
        for omitted in range(9):
            active = [m for m in range(9) if m != omitted]
            if original:
                locked = load_json(ctx.sources.ablation_path / f'lomo_fold{ctx.fold}_{ctx.family}_omit{omitted}.json')
                require(locked['selection_rows'] == ctx.train.tolist() and locked['protected_test_rows'] == ctx.test.tolist(), 'Original omission membership mismatch.')
                candidate = locked['search']['selected']
                threshold = locked['threshold']['threshold']
            else:
                search = ext.run_optimizer(y, p[:, active, :], counts[active], 'joint',
                    core.seed_for(args.seed, ctx.repeat, ctx.fold, ctx.family, search_seed, 'omission', omitted),
                    ctx.cfg['population'], ctx.cfg['generations'], tolerance=ctx.cfg['tolerance'])
                candidate = search['selected']
                q = p[:, active, :][:, np.arange(8), candidate['settings']] @ np.array(candidate['weights'])
                threshold = core.select_operating_threshold(y, q, ctx.cfg['specificity_floor'])['threshold']
                searches['omit:'+str(omitted)] = search
            settings, weights = np.full(9, 4), np.zeros(9)
            settings[active], weights[active] = candidate['settings'], candidate['weights']
            omissions.append(dict(active=active, settings=settings.tolist(), weights=weights.tolist(), threshold=threshold))
        sparse = subset_candidates(p[:, :, 4], y, selections['weight_only']['weights'],
            args.budgets, core.seed_for(args.seed, ctx.repeat, ctx.fold, ctx.family, search_seed, 'subsets'),
            args.random_weights, args.tolerance)
        selections.update(sparse['selected'])
        for method, candidate in selections.items():
            if method not in thresholds:
                q = np.sum(p[:, np.arange(9), candidate['settings']] * np.array(candidate['weights']), axis=1)
                thresholds[method] = core.select_operating_threshold(y, q, ctx.cfg['specificity_floor'])['threshold']
        return dict(selections=selections, thresholds=thresholds, omissions=omissions,
                    searches=searches, subset_search=sparse, selection_rows=ctx.train.tolist(),
                    protected_test_rows=ctx.test.tolist(), original_selections_reused=original, **key)
    selected = ctx.store.get('locked_selection', key, compute)
    require(selected['selection_rows'] == ctx.train.tolist() and selected['protected_test_rows'] == ctx.test.tolist(), 'Selection boundary changed.')
    return selected


def benchmark(ctx, selections, repeats):
    if not repeats: return []
    _, X, _, columns, _ = ctx.sources.recorded_data()
    blocks, scores, timing = {}, {}, {}
    for method, candidate in selections.items():
        active = candidate.get('active', list(range(9)))
        fitted = [ctx.branch(m, int(candidate['settings'][m]), fitted=True)['fitted'] for m in active]
        features = [columns[core.MODALITIES[m]] for m in active]
        w = np.array(candidate['weights'])[active]
        blocks[method] = dict(fitted=fitted, features=features, weights=w)
        memory = io.BytesIO(); joblib.dump(blocks[method], memory, compress=0)
        timing[method] = dict(serialized_model_bytes=memory.tell(), single=[], batch=[], single_cpu=[], batch_cpu=[])
    def predict(bundle, rows):
        ps = np.column_stack([core.predict_calibrated(fit, X[np.ix_(rows, cols)]) for fit, cols in zip(bundle['fitted'], bundle['features'])])
        return ps @ bundle['weights']
    for method, bundle in blocks.items():
        scores[method] = predict(bundle, ctx.test)
        predict(bundle, ctx.test[:1])
    rng = np.random.default_rng(core.seed_for(ctx.cfg['seed'], ctx.fold, ctx.family, 'benchmark'))
    for _ in range(repeats):
        for method in rng.permutation(list(blocks)):
            for name, rows in [('single', ctx.test[:1]), ('batch', ctx.test)]:
                wall, cpu = time.perf_counter(), time.process_time()
                result = predict(blocks[method], rows)
                timing[method][name].append(time.perf_counter()-wall)
                timing[method][name+'_cpu'].append(time.process_time()-cpu)
                require(np.allclose(result, scores[method][:len(rows)], atol=2e-12, rtol=0), 'Benchmark predictions changed.')
    output = []
    for method, t in timing.items():
        candidate = selections[method]
        active = candidate.get('active', list(range(9)))
        output.append(dict(repeat=ctx.repeat, fold=ctx.fold, family=ctx.family, method=method,
            benchmark_repetitions=repeats, batch_rows=len(ctx.test), active_modalities=len(active),
            required_input_features=sum(len(columns[core.MODALITIES[m]]) for m in active),
            serialized_model_bytes=t['serialized_model_bytes'],
            single_ms_median=1000*np.median(t['single']), single_cpu_ms_median=1000*np.median(t['single_cpu']),
            batch_ms_median=1000*np.median(t['batch']), batch_cpu_ms_median=1000*np.median(t['batch_cpu']),
            batch_ms_per_run=1000*np.median(t['batch'])/len(ctx.test),
            measurement_scope='precomputed-feature preprocessing, branch prediction, calibration and fusion; excludes raw-signal acquisition/extraction and I/O'))
    return output


def score_block(ctx, selection, search_seed, args):
    key = dict(repeat=ctx.repeat, fold=ctx.fold, family=ctx.family, search_seed=search_seed)
    def predict_candidate(candidate):
        active = candidate.get('active', list(range(9)))
        p, dimensions = np.zeros((len(ctx.test), 9)), 0
        for m in active:
            b = ctx.branch(m, int(candidate['settings'][m]))
            p[:, m] = b['probabilities']; dimensions += b['components']
        return all_scores(p, candidate['weights']), dimensions
    def compute():
        predictions = {}
        for method, candidate in selection['selections'].items():
            p, dimensions = predict_candidate(candidate)
            active = candidate.get('active', list(range(9)))
            if ctx.repeat == 0 and search_seed == 0 and method in BASE_METHODS:
                old = ctx.sources.parent.predictions
                old = old[(old.family == ctx.family) & (old.fold == ctx.fold) & (old.method == method) & (old.rule == 'primary')].set_index('row_id')
                require(np.allclose(old.loc[ctx.test, 'probability'], p[:, 0], atol=2e-12, rtol=0), 'Original full predictions were not reproduced.')
            predictions[method] = dict(probability=p, threshold=selection['thresholds'][method],
                active=active, dimensions=dimensions, settings=candidate['settings'], weights=candidate['weights'])
        omission = np.column_stack([predict_candidate(c)[0][:, 0] for c in selection['omissions']])
        timings = benchmark(ctx, selection['selections'], args.benchmark_repeats) if ctx.repeat == 0 and search_seed == 0 else []
        return dict(row_ids=ctx.test, predictions=predictions, omission_probabilities=omission,
                    omission_thresholds=[c['threshold'] for c in selection['omissions']], timings=timings, **key)
    return ctx.store.get('predictions', key, compute)


def metric_columns(y, q, thresholds):
    label = q >= np.asarray(thresholds)[:, None]
    tp = label[y == 1].sum(axis=0); fn = (y == 1).sum()-tp
    fp = label[y == 0].sum(axis=0); tn = (y == 0).sum()-fp
    recall, specificity = tp/(tp+fn), tn/(tn+fp)
    denominator = np.sqrt((tp+fp).astype(float)*(tp+fn)*(tn+fp)*(tn+fn))
    pp = np.clip(q, 1e-12, 1-1e-12)
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, accuracy=(tp+tn)/len(y),
        balanced_accuracy=(recall+specificity)/2, expert_recall=recall, specificity=specificity,
        f1=np.divide(2*tp, 2*tp+fp+fn, out=np.zeros(q.shape[1]), where=(2*tp+fp+fn)>0),
        mcc=np.divide(tp*tn-fp*fn, denominator, out=np.zeros(q.shape[1]), where=denominator>0),
        brier=((q-y[:, None])**2).mean(axis=0),
        log_loss=-(y[:, None]*np.log(pp)+(1-y[:, None])*np.log1p(-pp)).mean(axis=0))


def atomic_npz(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temp, path)


def original_table4(sources, bootstrap):
    frame = ext.read_csv(sources.ablation_path / 'predictions.csv')
    frame = frame[(frame.method == 'joint_nsga2') & (frame.rule == 'primary')]
    records, vectors = [], []
    metadata = sources.metadata
    for family in core.FAMILIES:
        full = frame[(frame.family == family) & (frame.experiment == 'full')].set_index('row_id').loc[metadata.row_id]
        reference = full.prediction.to_numpy(int)
        for experiment in ('reoptimized_lomo', 'frozen_dropout'):
            for m in range(9):
                alternative = frame[(frame.family == family) & (frame.experiment == experiment) & (frame.scenario == f'omit:{m}')].set_index('row_id').loc[metadata.row_id].prediction.to_numpy(int)
                point, boot = bootstrap.ba((alternative == sources.y).astype(float) - (reference == sources.y))
                records.append(dict(family=family, experiment=experiment, modality=core.MODALITIES[m],
                    estimate_pp=100*point[0], **transitions(metadata, reference, alternative)))
                vectors.append(boot[:, 0])
    return intervals(records, vectors, 'original_Table4_all_54_contrasts')


def summarize(sources, folder, store, plans, args):
    n, y, metadata = len(sources.y), sources.y, sources.metadata
    bootstrap = ClusterBootstrap(metadata, args.bootstrap, args.seed)
    aggregates, omission_aggregates = {}, {}
    metric_rows, seed_rows, flip_rows, weight_rows, timings = [], [], [], [], []
    for repeat, plan in enumerate(plans):
        for family in args.families:
            for seed in range(args.search_seeds):
                packed, omissions, covered = {}, np.full((n, 9), np.nan), np.zeros(n, int)
                for fold in plan:
                    key = dict(repeat=repeat, fold=fold['fold'], family=family, search_seed=seed)
                    def missing(): raise RuntimeError('Prediction checkpoint missing during report assembly.')
                    block = store.get('predictions', key, missing)
                    ids = np.array(block['row_ids'], int); covered[ids] += 1
                    require(np.array_equal(ids, fold['test']), 'Prediction checkpoint has wrong rows.')
                    omissions[ids] = block['omission_probabilities']
                    timings.extend(block['timings'])
                    for method, data in block['predictions'].items():
                        if method not in packed:
                            packed[method] = dict(q=np.full((n, 46), np.nan), thresholds=np.full(n, np.nan),
                                active=np.zeros((n, 9), bool), dimensions=[], required_features=[])
                        item = packed[method]; item['q'][ids] = data['probability']; item['thresholds'][ids] = data['threshold']
                        item['active'][np.ix_(ids, data['active'])] = True
                        item['dimensions'].append(data['dimensions'])
                        required = sum(len(sources.parent.manifest['active_columns'][core.MODALITIES[m]]) for m in data['active'])
                        item['required_features'].append(required)
                        for m in range(9):
                            weight_rows.append(dict(repeat=repeat, search_seed=seed, fold=fold['fold'], family=family,
                                method=method, modality=core.MODALITIES[m], active=int(m in data['active']),
                                weight=data['weights'][m], setting_index=data['settings'][m]))
                require((covered == 1).all() and np.isfinite(omissions).all(), 'Outer predictions do not cover each run exactly once.')
                require(all(np.isfinite(v['q']).all() and np.isfinite(v['thresholds']).all() for v in packed.values()), 'Incomplete model probabilities.')
                names = list(packed)
                atomic_npz(folder / 'predictions' / f'repeat{repeat}_seed{seed}_{family}.npz',
                    methods=np.array(names), row_ids=metadata.row_id.to_numpy(), subjects=metadata.Subject.to_numpy(),
                    y=y, probabilities=np.array([packed[m]['q'] for m in names]),
                    secondary_thresholds=np.array([packed[m]['thresholds'] for m in names]),
                    active=np.array([packed[m]['active'] for m in names]), omission_probabilities=omissions,
                    masks=np.array([ext.scenario_name(mask) for mask in MASKS]))
                for method, item in packed.items():
                    q, active = item['q'], item['active']
                    hit = (q >= .5) == y[:, None]
                    # Average only losses of selected active modalities, to avoid
                    # diluting sparse-model means with absent, unused sensors.
                    single_relevant = active.astype(float)
                    pair_relevant = np.column_stack([active[:, a] & active[:, b] for a, b in MASKS[10:]])
                    a1 = (hit[:, 1:10]*single_relevant).sum(axis=1)/single_relevant.sum(axis=1)
                    a2 = (hit[:, 10:]*pair_relevant).sum(axis=1)/pair_relevant.sum(axis=1)
                    key = family, method
                    if key not in aggregates:
                        aggregates[key] = dict(hit=np.zeros((n, 46)), active1=np.zeros(n), active2=np.zeros(n), count=0)
                    acc = aggregates[key]; acc['hit'] += hit; acc['active1'] += a1; acc['active2'] += a2; acc['count'] += 1
                    for rule, threshold in [('primary', np.full(n, .5)), ('recall_floor', item['thresholds'])]:
                        cols = metric_columns(y, q, threshold)
                        for j, mask in enumerate(MASKS):
                            row = dict(repeat=repeat, search_seed=seed, family=family, method=method, rule=rule,
                                scenario=ext.scenario_name(mask), missing_count=len(mask), n=n,
                                **{k: v[j] for k, v in cols.items()})
                            if j == 0:
                                row['roc_auc'] = ext.skm.roc_auc_score(y, q[:, 0])
                                row['average_precision'] = ext.skm.average_precision_score(y, q[:, 0])
                            metric_rows.append(row)
                        if rule == 'primary':
                            ba = cols['balanced_accuracy']
                            seed_rows.append(dict(repeat=repeat, search_seed=seed, family=family, method=method,
                                complete_ba=ba[0], single_mean_ba=ba[1:10].mean(), single_worst_ba=ba[1:10].min(),
                                pair_mean_ba=ba[10:].mean(), pair_worst_ba=ba[10:].min(),
                                active_single_mean_ba=.5*(a1[y == 0].mean()+a1[y == 1].mean()),
                                active_pair_mean_ba=.5*(a2[y == 0].mean()+a2[y == 1].mean()),
                                mean_active_modalities=float(active.sum(axis=1).mean()),
                                mean_required_features=float(np.mean(item['required_features'])),
                                mean_retained_dimensions=float(np.mean(item['dimensions']))))
                omission_hit = (omissions >= .5) == y[:, None]
                if family not in omission_aggregates: omission_aggregates[family] = dict(hit=np.zeros((n, 9)), count=0)
                omission_aggregates[family]['hit'] += omission_hit; omission_aggregates[family]['count'] += 1
                reference = (packed['joint_nsga2']['q'][:, 0] >= .5).astype(int)
                for experiment, predictions in [('reoptimized_lomo', omissions >= .5), ('frozen_dropout', packed['joint_nsga2']['q'][:, 1:10] >= .5)]:
                    for m in range(9):
                        delta = (predictions[:, m] == y).astype(float) - (reference == y)
                        flip_rows.append(dict(repeat=repeat, search_seed=seed, family=family, experiment=experiment,
                            modality=core.MODALITIES[m], delta_ba_pp=50*(delta[y == 0].mean()+delta[y == 1].mean()),
                            **transitions(metadata, reference, predictions[:, m])))
                log(f'assembled repeat {repeat+1}, search seed {seed+1}, {family}')
    core.atomic_csv(folder / 'metrics_by_repeat_seed.csv', metric_rows)
    core.atomic_csv(folder / 'seed_stability.csv', seed_rows)
    core.atomic_csv(folder / 'ablation_run_transitions.csv', flip_rows)
    core.atomic_csv(folder / 'selected_modalities_weights.csv', weight_rows)
    core.atomic_csv(folder / 'prediction_cost_by_fold.csv', timings)
    frequency = pd.DataFrame(weight_rows).groupby(['family', 'method', 'modality'], as_index=False).agg(selection_frequency=('active', 'mean'), mean_weight=('weight', 'mean'))
    core.atomic_csv(folder / 'modality_selection_frequency.csv', frequency)
    core.atomic_csv(folder / 'original_table4_uncertainty.csv', original_table4(sources, bootstrap))
    summaries, comparisons, comparison_vectors = [], [], []
    performance, boot_performance = {}, {}
    for key, acc in aggregates.items():
        require(acc['count'] == args.outer_repeats*args.search_seeds, 'Unequal replication across methods.')
        acc['hit'] /= acc['count']; acc['active1'] /= acc['count']; acc['active2'] /= acc['count']
        point, boot = bootstrap.ba(acc['hit'])
        a1, ab1 = bootstrap.ba(acc['active1']); a2, ab2 = bootstrap.ba(acc['active2'])
        stats = [point[0], point[1:10].mean(), point[1:10].min(), point[10:].mean(), point[10:].min(), a1[0], a2[0]]
        boots = [boot[:, 0], boot[:, 1:10].mean(axis=1), boot[:, 1:10].min(axis=1),
                 boot[:, 10:].mean(axis=1), boot[:, 10:].min(axis=1), ab1[:, 0], ab2[:, 0]]
        performance[key], boot_performance[key] = stats, boots
        for name, value, draws in zip(PERFORMANCE, stats, boots):
            lo, hi = np.quantile(draws, [.025, .975])
            summaries.append(dict(family=key[0], method=key[1], outcome=name, balanced_accuracy_pct=100*value,
                ci95_low_pct=100*lo, ci95_high_pct=100*hi, independent_pilots=len(bootstrap.subjects),
                outer_repeats=args.outer_repeats, search_seeds=args.search_seeds,
                estimand='BA averaged over fitted repeat/seed models; worst fixed mask reselected within each bootstrap draw'))
    for key, stats in performance.items():
        if key[1] == 'weight_only': continue
        control = key[0], 'weight_only'
        for j, name in enumerate(PERFORMANCE):
            comparisons.append(dict(family=key[0], method=key[1], reference='weight_only', outcome=name,
                                    estimate_pp=100*(stats[j]-performance[control][j])))
            comparison_vectors.append(boot_performance[key][j]-boot_performance[control][j])
    comparisons = intervals(comparisons, comparison_vectors, 'all_design_and_loss_comparisons_against_learned_noPCA')
    core.atomic_csv(folder / 'performance_cluster_intervals.csv', summaries)
    core.atomic_csv(folder / 'paired_comparisons_vs_learned.csv', comparisons)
    records, vectors = [], []
    for family, omitted in omission_aggregates.items():
        joint = aggregates[family, 'joint_nsga2']['hit']
        for experiment, hit in [('reoptimized_lomo', omitted['hit']/omitted['count']), ('frozen_dropout', joint[:, 1:10])]:
            point, boot = bootstrap.ba(hit-joint[:, [0]])
            for m in range(9):
                records.append(dict(family=family, experiment=experiment, modality=core.MODALITIES[m], estimate_pp=100*point[m]))
                vectors.append(boot[:, m])
    core.atomic_csv(folder / 'ablation_cluster_intervals.csv', intervals(records, vectors, 'all_54_repeated_ablation_contrasts'))
    seed_frame = pd.DataFrame(seed_rows)
    stability = seed_frame.groupby(['family', 'method']).agg({c: ['mean', 'std', 'min', 'max'] for c in ['complete_ba', 'pair_worst_ba', 'mean_active_modalities', 'mean_required_features', 'mean_retained_dimensions']})
    stability.columns = ['_'.join(c) for c in stability.columns]
    core.atomic_csv(folder / 'stability_summary.csv', stability.reset_index())
    report(folder, args, seed_frame, pd.DataFrame(summaries), pd.DataFrame(timings))
    return dict(status='passed', n=n, pilots=len(bootstrap.subjects), models=len(aggregates),
        outer_repeats=args.outer_repeats, search_seeds=args.search_seeds, draws=args.bootstrap,
        original_predictions_reconstructed=True, saved_branch_hashes_verified=True,
        all_outer_rows_covered_once_per_repeat_seed=True, no_test_labels_used_by_selection=True,
        confidence_scope='conditional on fitted models; not a full retraining bootstrap or external validation',
        one_expert_flip_ba_pp=50/np.sum(y == 1), one_novice_flip_ba_pp=50/np.sum(y == 0))


def report(folder, args, seeds, performance, timings):
    summary = performance[performance.outcome.isin(['complete', 'pair_worst', 'active_pair_mean'])].pivot(index=['family', 'method'], columns='outcome', values='balanced_accuracy_pct').reset_index()
    resources = seeds.groupby(['family', 'method'], as_index=False)[['mean_active_modalities', 'mean_required_features', 'mean_retained_dimensions']].mean()
    summary = summary.merge(resources, on=['family', 'method'])
    text = f'''# Reviewer follow-up results

Exploratory follow-up after seeing the original study. All {args.search_seeds} search seeds and {args.outer_repeats} outer split sequences are reported; no seed is selected using test performance. Three model families remain separate late-fusion systems.

## What was tested

The missing no-PCA learned-weight control is now tested under every single and paired loss, with its full-model weights, calibration and thresholds frozen. The original six full methods and the fixed modality budgets are scored on the same runs and masks.

Subset configurations use no PCA and exactly the stated number of active modality groups. Every subset at each budget is enumerated. Equal weights, restricted dense learned weights (positive floor 1e-6), and {args.random_weights} Dirichlet proposals are tested. Accuracy and robustness selectors use the SAME pool. Robust selection maximizes worst paired-loss inner balanced accuracy among candidates within {100*args.tolerance:.2f} points of the best complete inner score at that budget. This is a search preference, not a noninferiority claim. All budget results must be reported.

## Main comparison

Values below are percentages. Active-pair means average losses of actually selected modalities. Fixed global-mask minima use the same 36 pairs for all methods. The minimum is taken AFTER averaging each mask across repeat/seed models; seed_stability.csv also reports each individual fitted-system minimum.

{summary.to_markdown(index=False, floatfmt='.2f')}

## Uncertainty and small effects

The bootstrap samples whole pilots with replacement within experience class, retaining all their runs. Shared draws preserve paired comparisons. Metrics average correctness over repeat/seed models; they do not ensemble probabilities or turn repeats into new independent observations. Marginal percentile intervals and approximate simultaneous maximum-deviation bands are both supplied. The original Table 4 receives its own intervals and exact corrected/harmed-run and changed-pilot counts.

These intervals condition on fitted out-of-fold predictions. Repeated CV describes split and training sensitivity; optimizer repeats describe search sensitivity within each library. Neither creates more independent pilots or constitutes a full retraining bootstrap. Do not interpret the standard deviation across folds or seeds as an independent-sample standard error. There are only 11 expert pilots in the recorded cohort. Null or wide intervals remain valid findings.

## Resource claims

Modality groups are not necessarily distinct physical devices. Retained PCA dimensions are not sensor or feature-extraction savings. Required original features and active branches are reported separately. Cost measurements include preprocessing from the precomputed feature table, fitted branch inference, calibration and fusion. They exclude acquisition, raw feature extraction, startup and file I/O. Serialized bytes describe an uncompressed fitted prediction bundle, not peak RAM. Timings use one thread, warmed models, shuffled method order and {args.benchmark_repeats} measured repetitions on the user's machine; they are descriptive.

## Reading the results

1. Use original_table4_uncertainty.csv to revise the current ablation claims. Report both positive and negative transitions, not just net percentage changes.
2. Use paired_comparisons_vs_learned.csv to compare every method with the strongest learned no-PCA baseline. A point estimate alone does not establish superiority. Broad comparison-family bands address multiplicity approximately.
3. Use performance_cluster_intervals.csv and seed_stability.csv together. The former is conditional pilot-level uncertainty; the latter shows variation across fitted runs.
4. A smaller modality budget is a defensible trade-off only if its performance loss and uncertainty are acceptable. The 2-point inner tolerance is not permission to claim outer equivalence. Do not choose the best observed budget and present it as a prospectively validated winner.
5. If the original PCA method has no supported advantage, report that result. Reframe the contribution around the matched redesign/loss evaluation or the measured subset trade-offs rather than claiming a superior algorithm.

## Statistical sources

- Deen and de Rooij, ClusterBootstrap (Behavior Research Methods): https://doi.org/10.3758/s13428-019-01252-y
- Bengio and Grandvalet, No Unbiased Estimator of the Variance of K-Fold Cross-Validation (JMLR): https://jmlr.org/papers/v5/grandvalet04a.html
'''
    if not timings.empty:
        t = timings.groupby(['family', 'method'], as_index=False)[['serialized_model_bytes', 'single_ms_median', 'batch_ms_per_run']].median()
        text += '\n## Measured prediction cost\n\nMedians across the original outer folds.\n\n' + t.to_markdown(index=False, floatfmt='.3f') + '\n'
    (folder / 'REPORT.md').write_text(text, encoding='utf-8')


def experiment_options(args):
    return {k: getattr(args, k) for k in ('outer_repeats', 'search_seeds', 'bootstrap', 'seed',
        'budgets', 'random_weights', 'tolerance', 'benchmark_repeats', 'families')}


def run(sources, args):
    folder = args.output.resolve()
    for source in (sources.parent.folder, sources.ablation_path):
        require(folder != source and source not in folder.parents and folder not in source.parents,
                'Use an output directory separate from both original result trees.')
    plans, configs = [sources.parent.plan], [dict(sources.parent.cfg)]
    for repeat in range(1, args.outer_repeats):
        cfg = dict(sources.parent.cfg); cfg['seed'] = core.seed_for(args.seed, 'outer_repeat', repeat)
        plans.append(plan_for(sources.y, cfg, cfg['seed'])); configs.append(cfg)
    manifest = dict(version=VERSION, script_sha256=core.sha256(__file__), extension_sha256=EXTENSION_SHA,
        engine_sha256=ext.ENGINE_SHA, parent=str(sources.parent.folder),
        parent_identity=sources.parent.manifest['identity'], ablation=str(sources.ablation_path),
        ablation_identity=sources.ablation_manifest['identity'],
        parent_complete_sha256=core.sha256(sources.parent.folder / 'COMPLETE.json'),
        ablation_complete_sha256=core.sha256(sources.ablation_path / 'COMPLETE.json'),
        options=experiment_options(args), packages=core.versions(), plan_sha256=core.digest(plans),
        cohort=sources.parent.manifest['cohort'],
        selection_protocol='fixed budgets; full and pair-loss objectives use inner probabilities only',
        scope='exploratory same-cohort follow-up; run-stratified repeated nested CV; pilot-cluster conditional uncertainty')
    manifest['identity'] = core.digest(manifest)
    manifest = core.clean_json(manifest)
    with core.run_lock(folder):
        if (folder / 'manifest.json').exists():
            require(args.resume, 'Output exists. Use --resume with identical options, or choose another output directory.')
            require(load_json(folder / 'manifest.json') == manifest, 'Code, inputs or options changed. Use a new output directory.')
            core.verify_stage_tree(folder)
        else:
            require(not args.resume, 'Cannot resume a folder without a manifest.')
            require(not any(p.name != '.run.lock' for p in folder.iterdir()), 'Output directory is not empty.')
            core.atomic_json(folder / 'manifest.json', manifest)
            core.atomic_json(folder / 'split_plans.json', dict(plans=plans, configs=configs))
        if (folder / 'COMPLETE.json').exists():
            core.verify_completed(folder, manifest['identity'])
            log('Completed output verified; no fits or searches repeated.')
            return
        store = core.StageStore(folder, manifest['identity'])
        start, cpu = time.perf_counter(), time.process_time()
        for repeat, (plan, cfg) in enumerate(zip(plans, configs)):
            for split in plan:
                for family in args.families:
                    ctx = FoldContext(sources, store, repeat, split, family, cfg)
                    log(f'repeat {repeat+1}/{args.outer_repeats}, fold {ctx.fold}/{cfg["outer_folds"]}, {family}: prediction library')
                    library = ctx.library()
                    for seed in range(args.search_seeds):
                        log(f'  search seed {seed+1}/{args.search_seeds}: selection, before outer scoring')
                        selection = select_models(ctx, library, seed, args)
                        core.atomic_json(folder / 'selections' / f'repeat{repeat}_fold{ctx.fold}_{family}_seed{seed}.json', selection)
                        log('  selections locked; evaluating full, single-loss and pair-loss models')
                        score_block(ctx, selection, seed, args)
                        core.atomic_json(folder / 'PROGRESS.json', dict(last_complete_repeat=repeat,
                            last_complete_fold=ctx.fold, last_complete_family=family, last_complete_search_seed=seed,
                            stages_created=store.created, stages_reused=store.reused))
                    del ctx, library
        log('Fitting and searches complete; constructing paired cluster intervals and tables')
        validation = summarize(sources, folder, store, plans, args)
        core.atomic_json(folder / 'validation.json', validation)
        core.atomic_json(folder / 'runtime.json', dict(invocation_wall_seconds=time.perf_counter()-start,
            invocation_cpu_seconds=time.process_time()-cpu, stages_created=store.created, stages_reused=store.reused,
            note='Invocation timing excludes previous invocations; wall time can include laptop sleep.'))
        outputs = [p for p in folder.rglob('*') if p.is_file() and 'stages' not in p.relative_to(folder).parts
                   and p.suffix in ('.csv', '.json', '.npz', '.md') and p.name != 'COMPLETE.json']
        core.atomic_json(folder / 'COMPLETE.json', dict(identity=manifest['identity'], files={str(p.relative_to(folder)): core.sha256(p) for p in outputs}))
        log(f'COMPLETE: {folder}')


def unit_checks():
    rng = np.random.default_rng(73)
    p = rng.random((24, 9)); w = rng.dirichlet(np.ones(9))
    q = all_scores(p, w)
    for i, missing in enumerate(MASKS):
        available = np.array([m not in missing for m in range(9)])
        expected = ext.fuse_available(p, w, available)[0]
        require(np.allclose(q[:, i], expected, atol=1e-14), 'Availability mismatch against audited engine.')
    one = np.zeros(9); one[0] = 1
    require(np.allclose(all_scores(p, one)[:, 1], p[:, 1:].mean(axis=1)), 'Zero-weight fallback mismatch.')
    metadata = pd.DataFrame(dict(Subject=np.repeat(np.arange(8), 3), y=np.repeat([0, 0, 0, 0, 1, 1, 1, 1], 3)))
    bs = ClusterBootstrap(metadata, 199, 123)
    point, boot = bs.ba(np.ones(24))
    require(point[0] == 1 and np.allclose(boot, 1), 'Perfect classifier bootstrap failed.')
    pt, bt = bs.ba(np.zeros(24))
    require(pt[0] == 0 and np.allclose(bt, 0), 'Paired null bootstrap failed.')
    y = metadata.y.to_numpy(); before = y.copy(); after = y.copy(); after[-1] = 0
    t = transitions(metadata, before, after)
    require(t['expert_harmed_runs'] == 1 and t['changed_pilots'] == 1, 'Run-transition accounting failed.')
    pt, bt = bs.ba((after == y).astype(float)-(before == y))
    require(np.isclose(pt[0], -1/24), 'One expert flip has wrong BA contribution.')
    require(np.unique(bt).size > 1, 'Cluster variation was lost.')
    sparse = subset_candidates(p, y, w, [3, 9], 23, 0, .02)
    for name, candidate in sparse['selected'].items():
        k = candidate['k']
        require(np.count_nonzero(candidate['weights']) == k, 'Sparse candidate does not use exactly its budget.')
        pool = [c for c in sparse['candidates'] if c['k'] == k]
        if 'robust' in name:
            require(candidate['balanced_accuracy'] >= max(c['balanced_accuracy'] for c in pool)-.02-1e-12, 'Robust selector violated its complete-score tolerance.')
    m = metric_columns(y, q, np.full(len(y), .5))
    require(np.allclose(m['balanced_accuracy'], balanced(y, q >= .5)), 'Vectorized metrics mismatch.')
    return dict(availability_masks=46, paired_bootstrap=True, run_flip_accounting=True,
                sparse_budget_and_tolerance=True, vector_metrics=True)


def preflight(sources, args):
    parent = sources.parent
    missing = 0
    for p in parent.plan:
        for family in args.families:
            for m in range(9):
                for s in range(5):
                    missing += sources.old_branch(family, p['fold'], m, s, p['test']) is None
    branches_per_new_repeat = parent.cfg['outer_folds'] * len(args.families) * 9 * 5 * parent.cfg['inner_folds']
    fits = parent.cfg['calibration_folds'] + 1
    fits *= parent.cfg['tpe_trials'][args.families[0]] * parent.cfg['tuning_folds'] + 1
    result = dict(status='ready', parent=str(parent.folder), ablation=str(sources.ablation_path),
        options=experiment_options(args), input_rows=len(sources.y), pilots=int(sources.metadata.Subject.nunique()),
        noPCA_loss_control_requires_new_training=False,
        maximum_missing_original_outer_branches=missing,
        additional_library_branches_for_requested_outer_repeats=branches_per_new_repeat*(args.outer_repeats-1),
        base_fits_per_calibrated_branch=fits,
        note='A one-repeat/one-search-seed audit reuses old selections and no-PCA subset branches. Additional optimizer seeds may need missing PCA outer refits. Additional outer repeats require full nested libraries; expect a much longer run. No training was started.')
    print(json.dumps(core.clean_json(result), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'check', 'self-test'):
        p = sub.add_parser(name)
        synthetic = name == 'self-test'
        p.add_argument('--parent', type=Path, default=ext.SYNTHETIC_PARENT if synthetic else DEFAULT_PARENT)
        p.add_argument('--ablation', type=Path, default=ext.ROOT/'synthetic_validation' if synthetic else DEFAULT_ABLATION)
        p.add_argument('--output', type=Path, default=HERE/'synthetic_validation' if synthetic else DEFAULT_OUTPUT)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--outer-repeats', type=int, default=2 if synthetic else 3,
                       help='Includes the original split sequence; new sequences refit all nested branches.')
        p.add_argument('--search-seeds', type=int, default=2 if synthetic else 5,
                       help='Includes original selections for repeat 0, seed 0; remaining seeds repeat all fusion/omission searches.')
        p.add_argument('--bootstrap', type=int, default=199 if synthetic else 10000)
        p.add_argument('--seed', type=int, default=20261020)
        p.add_argument('--budgets', type=int, nargs='+', default=[3, 9] if synthetic else [3, 5, 7, 9])
        p.add_argument('--random-weights', type=int, default=0 if synthetic else 2)
        p.add_argument('--tolerance', type=float, default=.02, help='Inner complete-BA allowance for robust subset selection; not an outer noninferiority margin.')
        p.add_argument('--benchmark-repeats', type=int, default=2 if synthetic else 7)
        p.add_argument('--families', nargs='+', choices=list(core.FAMILIES), default=list(core.FAMILIES))
    args = parser.parse_args()
    try:
        require(args.outer_repeats >= 1 and args.search_seeds >= 1, 'Repeat counts must be positive.')
        require(args.bootstrap >= 99 and args.random_weights >= 0 and args.benchmark_repeats >= 0, 'Invalid sample counts.')
        require(0 <= args.tolerance <= .1, 'Tolerance must lie between 0 and 0.1.')
        require(len(set(args.budgets)) == len(args.budgets) and all(3 <= k <= 9 for k in args.budgets), 'Budgets must be unique integers 3 through 9.')
        require(len(set(args.families)) == len(args.families), 'Duplicate model families.')
        with threadpool_limits(limits=1):
            sources = Sources(args.parent, args.ablation)
            if args.command == 'check':
                preflight(sources, args)
            else:
                if args.command == 'self-test':
                    require(sources.parent.manifest['cohort'] == 'synthetic', 'Self-test refuses recorded data.')
                    checks = unit_checks()
                else:
                    require(sources.parent.manifest['cohort'] == 'recorded', 'Use self-test for synthetic data.')
                run(sources, args)
                if args.command == 'self-test':
                    # Separate verification artifact is not a scientific result.
                    core.atomic_json(args.output / 'SELF_TEST.json', checks)
    except KeyboardInterrupt:
        log('Interrupted. Completed stages remain reusable; restart with identical arguments and --resume.')
        raise SystemExit(130)
    except Exception as exc:
        log(f'ERROR: {exc}')
        raise


if __name__ == '__main__':
    main()
