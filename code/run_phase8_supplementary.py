"""V6.3: explicitly post-registration, internally matched Phase 8 analysis.
Never changes the strict Phase 8 runner, registered pipeline or reference table.
Run only after recording the dated amendment and satisfying local data governance.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from threadpoolctl import threadpool_info
import paper01_pipeline as p
import recalibration
import run_phase8 as original

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-7  # unchanged strict archival comparison; also used for local checks
PINNED = {'numpy': '2.3.5', 'pandas': '2.2.3', 'scipy': '1.17.0',
          'scikit-learn': '1.8.0', 'xgboost': '3.1.3'}
PIPELINE_SHA = '6ef897553523e9f873374ffd2080a951d554d598ddd12143823ec27a14800be8'
STRICT_RUNNER_SHA = '9855916502e2509495d77b5160c0fe68005ae7fd153980bdb37715a385494614'
ARCHIVE_SHA = '815579675318237e4aa68642ab0e5d44958d1be01dbd34f904922734f7eb1998'
EXPECTED = {'anaemia': (4395, 2367), 'stunting': (4422, 860)}
ARMS = ('A', 'B', 'C', 'D')
BASE_ARMS = (('A', 'E6', False), ('B', 'E8', True))
ANALYSIS = 'post_registration_supplementary_linux_v6_3'
METRICS = tuple(original.METRICS)
MODELS = tuple(p.GRID)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def versions():
    return dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                **{'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__})


def passed(diff):
    return bool(np.isfinite(diff) and abs(diff) < TOL)


def references(base, outcomes, models):
    ref = {}
    for o in outcomes:
        for m in models:
            for arm, config, _ in BASE_ARMS:
                rr = base[(base.outcome == o) & (base.model == m) &
                          (base.configuration == config) & (base.variant == 'primary') & (base.seed == 42)]
                require(len(rr) == 1, f'Missing/duplicate archived reference: {o}/{m}/{config}')
                vals = {metric: float(rr.iloc[0][metric]) for metric in METRICS}
                require(all(np.isfinite(list(vals.values()))), 'Non-finite archived references')
                require(int(rr.iloc[0]['n']) == EXPECTED[o][0], 'Archived sample size mismatch')
                ref[o, m, arm] = vals
    return ref


def check_fold_log(logs, k):
    selected = [q for q in logs if q.get('status') == 'selected']
    require(len(selected) == k * len(ARMS), 'Wrong number of selected fold-arm records')
    keys = [(q['fold'], q['arm']) for q in selected]
    require(set(keys) == {(j, a) for j in range(k) for a in ARMS}, 'Wrong or duplicated fold-arm keys')
    lookup = {(q['fold'], q['arm']): q for q in selected}
    for q in selected:
        require(q.get('outer_psu_overlap') == 0 and q.get('inner_coverage_ok') is True,
                'Validation audit did not pass')
        require(all(np.isfinite([q['intercept'], q['slope'], q['inner_brier']])),
                'Non-finite calibration or tuning value')
    for j in range(k):
        a = lookup[j, 'A']
        for c in ('C', 'D'):
            q = lookup[j, c]
            require(q['candidate'] == a['candidate'] and q['inner_brier'] == a['inner_brier'],
                    'Recalibration arm did not share A base candidate')
    return lookup


def run(args, datasets, ref, provenance):
    smoke = args.smoke
    k, nboot = (3, 30) if smoke else (5, 2000)
    label = 'synthetic_smoke_v6_3' if smoke else ANALYSIS
    out = args.out
    # Even on failure, preserve completed aggregate rows and distinct check tables.
    tables = {
        'performance': [], 'paired_conditional_intervals': [], 'fold_log': [],
        'baseline_checks': [], 'local_baseline_checks': [], 'local_prediction_checks': [],
        'local_candidate_checks': [], 'failures': []
    }
    empty_columns = {
        'performance': ['analysis_type', 'outcome', 'model', 'arm'],
        'paired_conditional_intervals': ['analysis_type', 'outcome', 'model', 'contrast', 'metric'],
        'fold_log': ['analysis_type', 'outcome', 'model', 'fold', 'status', 'arm'],
        'baseline_checks': ['analysis_type', 'outcome', 'model', 'arm', 'metric', 'difference', 'passed'],
        'local_baseline_checks': ['analysis_type', 'outcome', 'model', 'arm', 'metric', 'difference', 'passed'],
        'local_prediction_checks': ['analysis_type', 'outcome', 'model', 'arm', 'max_abs_difference', 'passed'],
        'local_candidate_checks': ['analysis_type', 'outcome', 'model', 'arm', 'fold', 'passed'],
        'failures': ['analysis_type', 'outcome', 'model', 'stage', 'error_type'],
    }
    n_tasks = len(datasets) * len(args.models)
    def save(final=False):
        for name, rows in tables.items():
            pd.DataFrame(rows, columns=None if rows else empty_columns[name]).to_csv(out / (name + '.csv'), index=False)
        expected = {'performance': n_tasks*4, 'paired_conditional_intervals': n_tasks*12,
                    'selected_fold_rows': n_tasks*k*4, 'baseline_checks': 0 if smoke else n_tasks*8,
                    'local_baseline_checks': n_tasks*8, 'local_prediction_checks': n_tasks*2,
                    'local_candidate_checks': n_tasks*k*2}
        selected = [q for q in tables['fold_log'] if q.get('status') == 'selected']
        actual = {key: len(tables[key]) for key in expected if key != 'selected_fold_rows'}
        actual['selected_fold_rows'] = len(selected)
        counts = {name: sum(q['passed'] for q in tables[name]) for name in
                  ('baseline_checks', 'local_baseline_checks', 'local_prediction_checks', 'local_candidate_checks')}
        local_checks_pass = all(counts[name] == expected[name] for name in
                                ('local_baseline_checks', 'local_prediction_checks', 'local_candidate_checks'))
        complete = final and actual == expected and local_checks_pass and not tables['failures']
        status = dict(analysis_type=label, synthetic=smoke, models=list(args.models),
                      final=final, complete=complete, expected_rows=expected, actual_rows=actual,
                      failed_tasks=len(tables['failures']), passed_checks=counts,
                      registered_all_pass=None if smoke else counts['baseline_checks'] == expected['baseline_checks'],
                      registered_gate='not_evaluated_for_smoke' if smoke else 'archival_diagnostic_only; strict runner unchanged',
                      local_gate_pass=local_checks_pass, conditional_intervals=True, active_arms=list(ARMS),
                      candidate_failure_records=sum(q.get('status') != 'selected' for q in tables['fold_log']),
                      fallback_folds=sum(bool(q.get('fallback_used')) for q in selected),
                      negative_slope_folds=sum(bool(q.get('negative_slope')) for q in selected),
                      registered_pipeline_sha256=provenance['registered_pipeline_sha256'])
        (out/'status.json').write_text(json.dumps(status, indent=2) + '\n')
        return status

    save()
    for o, d in datasets.items():
        for model in args.models:
            key = dict(analysis_type=label, outcome=o, model=model)
            stage = 'four_arm_fit'; t = time.monotonic()
            try:
                print(o, model, 'starting four-arm fit', flush=True)
                store, logs = original.fit_all(d, model, k, smoke)
                tables['fold_log'].extend(dict(**key, **q) for q in logs)
                lookup = check_fold_log(logs, k)
                require(set(store) == set(ARMS), 'Missing/extra prediction arms')
                for pr in store.values():
                    require(np.asarray(pr).shape == (len(d),) and np.isfinite(pr).all()
                            and (pr >= 0).all() and (pr <= 1).all(), 'Invalid held-out predictions')
                point = original.metrics(d, store)
                require(all(np.isfinite(list(sc.values())).all() for sc in point.values()),
                        'Non-finite arm metric')
                stage = 'archived_comparison'
                archival_pass = 0
                if not smoke:
                    for arm, config, _ in BASE_ARMS:
                        for metric in METRICS:
                            registered = ref[o, model, arm][metric]
                            actual = float(point[arm][metric]); diff = actual - registered
                            ok = passed(diff); archival_pass += ok
                            tables['baseline_checks'].append(dict(**key, arm=arm, configuration=config,
                                  metric=metric, registered=registered, supplementary=actual, difference=diff, passed=ok))
                # Independently refit both original nested baselines in this exact environment.
                # Do not substitute archived results or choose the closer-to-reference fit.
                stage = 'local_baseline_validation'
                local_ok = True
                for arm, config, weighted in BASE_ARMS:
                    print(o, model, arm, 'independent original-fitter check', flush=True)
                    pred, hard, base_logs, _ = p.nested(d, k, 'cluster', 'cluster', model, weighted, 42, True, smoke)
                    require(np.asarray(pred).shape == (len(d),) and np.isfinite(pred).all(), 'Invalid independent predictions')
                    maxdiff = float(np.max(np.abs(store[arm]-pred))); ok = passed(maxdiff); local_ok &= ok
                    tables['local_prediction_checks'].append(dict(**key, arm=arm, configuration=config,
                          max_abs_difference=maxdiff, passed=ok))
                    independent = p.metrics(d.y, pred, hard, d.w)
                    for metric in METRICS:
                        actual = float(point[arm][metric]); reference = float(independent[metric]); diff = actual-reference
                        ok = passed(diff); local_ok &= ok
                        tables['local_baseline_checks'].append(dict(**key, arm=arm, configuration=config,
                              metric=metric, supplementary=actual, independent_local=reference, difference=diff, passed=ok))
                    chosen = [q for q in base_logs if q.get('status') == 'selected']
                    require(len(chosen) == k and {q['fold'] for q in chosen} == set(range(k)), 'Independent fitter is missing selected folds')
                    for q in chosen:
                        local = lookup[q['fold'], arm]
                        diff = float(local['inner_brier'] - q['inner_brier'])
                        ok = local['candidate'] == q['candidate'] and passed(diff); local_ok &= ok
                        tables['local_candidate_checks'].append(dict(**key, arm=arm, fold=q['fold'],
                              supplementary_candidate=local['candidate'], independent_candidate=q['candidate'],
                              inner_brier_difference=diff, passed=ok))
                require(local_ok, 'Independent local baseline check failed; no accepted four-arm result')
                stage = 'conditional_bootstrap'
                iv = original.boot(d, store, point, nboot)
                expected_iv = {(f'{a}-{b}', m) for a,b in original.PAIRS for m in ('auroc','brier')}
                require(len(iv) == len(expected_iv) and {(q['contrast'], q['metric']) for q in iv} == expected_iv,
                        'Wrong interval count or contrasts')
                require(all(0 < q['successful_replicates'] <= nboot and
                            np.isfinite([q['delta'], q['lower'], q['upper']]).all() for q in iv), 'Invalid bootstrap results')
                require(len({q['successful_replicates'] for q in iv}) == 1, 'Unmatched bootstrap draw counts')
                tables['performance'].extend(dict(**key, arm=arm, n=len(d), **point[arm]) for arm in ARMS)
                tables['paired_conditional_intervals'].extend(dict(**key, **q) for q in iv)
                print(o, model, 'complete', round(time.monotonic()-t, 1), 's',
                      '| archived checks:', 'not applicable' if smoke else f'{archival_pass}/8', flush=True)
            except Exception as exc:
                # Avoid exporting exceptions with sensitive paths or record details.
                tables['failures'].append(dict(**key, stage=stage, error_type=type(exc).__name__))
                print(o, model, 'FAILED', stage, type(exc).__name__, flush=True)
            save()
    status = save(final=True)
    print(json.dumps(status, indent=2), flush=True)
    return 0 if status['complete'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--archive', type=Path)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS), help='Smoke only; all four required for Ghana')
    ap.add_argument('--amendment-recorded', action='store_true', help='Attest dated post-registration amendment has been archived before run')
    ap.add_argument('--ethics-confirmed', action='store_true')
    ap.add_argument('--dhs-environment-confirmed', action='store_true')
    args = ap.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error('Choose a new or empty output directory')
    if len(set(args.models)) != len(args.models): ap.error('Duplicate models')
    if args.smoke and args.archive: ap.error('Smoke never accepts an archive')
    if not args.smoke:
        if not (args.archive and args.amendment_recorded and args.ethics_confirmed and args.dhs_environment_confirmed):
            ap.error('Ghana requires archive plus actual amendment, ethics and DHS confirmations')
        if tuple(args.models) != MODELS: ap.error('Ghana requires all four models in original order')
        if sys.platform != 'linux' or sys.version_info[:3] != (3,13,5) or versions() != PINNED:
            ap.error('Ghana requires Linux and the pinned Python/package versions')
    if tuple(original.ARMS) != ARMS or METRICS != ('auroc','brier','calibration_intercept','calibration_slope'):
        ap.error('Unexpected original Phase 8 arms or metrics')
    pipe_sha = sha(p.__file__); runner_sha = sha(original.__file__); recalc_sha = sha(recalibration.__file__)
    if pipe_sha != PIPELINE_SHA or runner_sha != STRICT_RUNNER_SHA:
        ap.error('Registered pipeline or V6.2 Phase 8 runner hash mismatch; do not proceed')
    provenance = dict(analysis_type='synthetic_smoke_v6_3' if args.smoke else ANALYSIS,
        python=sys.version, platform=platform.platform(), versions=versions(),
        registered_pipeline_sha256=pipe_sha, strict_runner_sha256=runner_sha,
        recalibration_sha256=recalc_sha, supplementary_runner_sha256=sha(__file__),
        threadpools=[{k:v for k,v in q.items() if k!='filepath'} for q in threadpool_info()],
        amendment_recorded=bool(args.amendment_recorded), ethics_confirmed=bool(args.ethics_confirmed),
        dhs_environment_confirmed=bool(args.dhs_environment_confirmed), tolerance=TOL)
    ref = {}; summary = None
    if args.smoke:
        datasets = p.synthetic()
    else:
        amendment = ROOT/'PHASE8_V6_3_AMENDMENT.md'
        baseline = ROOT/'evidence'/'registered_primary_performance.csv'
        if not amendment.is_file() or not baseline.is_file(): ap.error('Missing amendment or archived registered results')
        archive_sha = sha(args.archive)
        if archive_sha != ARCHIVE_SHA: ap.error('DHS archive hash mismatch')
        provenance.update(archive_sha256=archive_sha, registered_reference_sha256=sha(baseline),
                          amendment_sha256=sha(amendment))
        ref = references(pd.read_csv(baseline), EXPECTED, MODELS)
        datasets, summary, _, _ = p.prepare(args.archive)
        require(set(datasets) == set(EXPECTED), 'Unexpected analytical outcomes')
        for o, d in datasets.items():
            require((len(d), int(d.y.sum())) == EXPECTED[o] and d.psu.nunique() == 615 and
                    d.stratum.nunique() == 32, 'Registered sample/design mismatch')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'environment.json').write_text(json.dumps(provenance, indent=2)+'\n')
    if summary is not None: summary.to_csv(args.out/'sample_audit.csv', index=False)
    return run(args, datasets, ref, provenance)


if __name__ == '__main__':
    raise SystemExit(main())
