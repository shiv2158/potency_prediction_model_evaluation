# QSAR benchmarking pipeline; called by submit_job.sh for each protein/threshold pair.

import sys, os, json, time, warnings, psutil
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC as ClassicalSVC
from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold,
    StratifiedShuffleSplit, GroupShuffleSplit,
    ParameterGrid, train_test_split,
)
try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_SGKF = True
except ImportError:
    HAS_SGKF = False
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    cohen_kappa_score, confusion_matrix, accuracy_score,
)
from umap import UMAP
from rdkit.Chem import MolFromSmiles
from rdkit.Chem.Scaffolds import MurckoScaffold
from qiskit_aer import AerSimulator
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap, RealAmplitudes
from qiskit_algorithms.optimizers import SPSA
from qiskit_algorithms.state_fidelities import ComputeUncompute
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import VQC
warnings.filterwarnings("ignore")

result_df = pd.read_csv("data.csv")
BASE_DIR  = "results"
os.makedirs(BASE_DIR, exist_ok=True)
VQC_LABELS = ['zf_ra1_linear', 'zf_ra2_linear', 'zzf_ra1_full', 'zzf_ra2_linear']

# --- 1. CUSTOM SKLEARN TRANSFORMERS ---

# Keeps the top-k fingerprint bits by p(1-p) variance; used for p53 (N < 50).
class TopKVarianceSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k=15, min_threshold=0.09):
        self.k             = k
        self.min_threshold = min_threshold

    def fit(self, X, y=None):
        v     = np.var(np.asarray(X, dtype=float), axis=0)
        valid = np.where(v >= self.min_threshold)[0]
        self.top_indices_ = (
            valid[np.argsort(v[valid])[::-1]][:self.k]
            if len(valid) else np.argsort(v)[-self.k:]
        )
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.top_indices_]


# Kernel PCA with the Tanimoto/Jaccard kernel for binary fingerprints; used for N < 500.
class TanimotoKPCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=20):
        self.n_components = n_components

    @staticmethod
    def _tanimoto(A, B):
        A  = np.asarray(A, dtype=float)
        B  = np.asarray(B, dtype=float)
        ab = A @ B.T
        a2 = np.sum(A ** 2, axis=1, keepdims=True)
        b2 = np.sum(B ** 2, axis=1, keepdims=True).T
        return ab / (a2 + b2 - ab + 1e-8)

    def fit(self, X, y=None):
        self.train_X_ = np.asarray(X, dtype=float)
        self.kpca_    = KernelPCA(n_components=self.n_components, kernel='precomputed')
        self.kpca_.fit(self._tanimoto(self.train_X_, self.train_X_))
        return self

    def transform(self, X):
        return self.kpca_.transform(self._tanimoto(np.asarray(X, dtype=float), self.train_X_))


# UMAP with Jaccard metric for binary fingerprints; used for N >= 500.
class JaccardUMAP(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=20, n_neighbors=15):
        self.n_components = n_components
        self.n_neighbors  = n_neighbors

    def fit(self, X, y=None):
        self.umap_ = UMAP(n_components=self.n_components,
                          n_neighbors =self.n_neighbors,
                          metric      ='jaccard',
                          random_state=42)
        self.umap_.fit(np.asarray(X))
        return self

    def transform(self, X):
        return self.umap_.transform(np.asarray(X))


# --- 2. UTILITY FUNCTIONS ---

# Unpacks confusion matrix safely when only one class is predicted.
def safe_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    elif np.all(y_pred == 0):
        tn = int(np.sum(y_true == 0))
        fn = int(np.sum(y_true == 1))
        fp = tp = 0
    else:
        tp = int(np.sum(y_true == 1))
        fp = int(np.sum(y_true == 0))
        tn = fn = 0
    return int(tn), int(fp), int(fn), int(tp)


# Computes the full classification metric set; returns None for undefined metrics.
def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = safe_confusion_matrix(y_true, y_pred)
    n_true  = len(np.unique(y_true))
    n_pred  = len(np.unique(y_pred))
    return {
        "roc_auc":  float(roc_auc_score(y_true, y_prob))
                    if n_true >= 2 else None,
        "pr_auc":   float(average_precision_score(y_true, y_prob))
                    if n_true >= 2 else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1":       float(f1_score(y_true, y_pred, zero_division=0)),
        "kappa":    float(cohen_kappa_score(y_true, y_pred))
                    if n_pred >= 2 else 0.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def get_resource_usage():
    p   = psutil.Process(os.getpid())
    mem = p.memory_info().rss / (1024 ** 2)
    cpu = psutil.cpu_percent(interval=0.1)
    return mem, cpu


def save_metadata(target, threshold, model_name, data, results_dir):
    path = os.path.join(results_dir, target, str(threshold), model_name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "metrics.json"), "w") as fh:
        json.dump(data, fh, indent=4, default=str)


# Returns candidate pIC50 thresholds from dataset quartiles and pharmacological anchors.
def get_dynamic_thresholds(series):
    d   = series.describe()
    pts = {round(d['25%'], 2), round(d['50%'], 2), round(d['75%'], 2)}
    for anchor in [6.0, 7.0, 8.0]:
        if series.ge(anchor).sum() >= 5 and series.lt(anchor).sum() >= 5:
            pts.add(float(anchor))
    return sorted(pts)


# Maps each compound to an integer Bemis-Murcko scaffold group.
def get_scaffold_groups(smiles_arr):
    scaffolds = []
    for smi in smiles_arr:
        mol = MolFromSmiles(str(smi))
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) if mol else str(smi)
        except Exception:
            sc = str(smi)
        scaffolds.append(sc)
    uid = {s: i for i, s in enumerate(set(scaffolds))}
    return np.array([uid[s] for s in scaffolds])


# --- 3. TIER CONFIGURATION AND HYPERPARAMETER GRIDS ---

# Returns the feature-engineering strategy and CV protocol for a given dataset size.
def get_tier_config(target_name, N):
    if N < 50:
        return dict(tier='critical',     q_bits=6,  val_repeats=10,
                    ecfp=TopKVarianceSelector(k=15, min_threshold=0.09),
                    phys_pca=False, vf_thresh=0.10 * 0.90)
    if N < 200:
        return dict(tier='very_small',   q_bits=8,  val_repeats=1,
                    ecfp=TanimotoKPCA(n_components=20),
                    phys_pca=True, vf_thresh=0.07 * 0.93)
    if N < 500:
        return dict(tier='small',        q_bits=8,  val_repeats=1,
                    ecfp=TanimotoKPCA(n_components=30),
                    phys_pca=True, vf_thresh=0.06 * 0.94)
    if N < 1000:
        return dict(tier='small_medium', q_bits=8,  val_repeats=1,
                    ecfp=JaccardUMAP(n_components=30, n_neighbors=15),
                    phys_pca=True, vf_thresh=0.05 * 0.95)
    if N < 5000:
        return dict(tier='medium',       q_bits=10, val_repeats=1,
                    ecfp=JaccardUMAP(n_components=50, n_neighbors=15),
                    phys_pca=True, vf_thresh=0.05 * 0.95)
    return     dict(tier='large',        q_bits=10, val_repeats=1,
                    ecfp=JaccardUMAP(n_components=75, n_neighbors=30),
                    phys_pca=True, vf_thresh=0.03 * 0.97)


# Returns tier-specific hyperparameter grids for RF, GBC, and NN.
def get_model_grids(tier):
    if tier == 'critical':
        rf = {'clf__n_estimators':    [100, 200],
              'clf__max_depth':        [2, 3],
              'clf__min_samples_leaf': [3, 5],
              'clf__max_features':     ['sqrt']}
        gbc = {'clf__n_estimators':   [100, 200],
               'clf__learning_rate':  [0.05, 0.1],
               'clf__max_depth':      [2, 3]}
        nn = {'clf__hidden_layer_sizes': [(16,), (32,)],
              'clf__alpha':              [1e-3, 1e-2]}
    elif tier in ('very_small', 'small'):
        rf = {'clf__n_estimators':    [100, 200, 500],
              'clf__max_depth':        [3, 5, 10],
              'clf__min_samples_leaf': [1, 2, 4],
              'clf__max_features':     ['sqrt', 'log2']}
        gbc = {'clf__n_estimators':   [100, 200],
               'clf__learning_rate':  [0.01, 0.05, 0.1],
               'clf__max_depth':      [2, 3, 4],
               'clf__subsample':      [0.8, 1.0]}
        nn = {'clf__hidden_layer_sizes': [(32,), (64,), (32, 16)],
              'clf__alpha':              [1e-4, 1e-3]}
    elif tier == 'small_medium':
        rf = {'clf__n_estimators':    [100, 200, 500],
              'clf__max_depth':        [3, 5, 10, None],
              'clf__min_samples_leaf': [1, 2, 4],
              'clf__max_features':     ['sqrt', 'log2']}
        gbc = {'clf__n_estimators':          [100, 200, 500],
               'clf__learning_rate':          [0.01, 0.05, 0.1],
               'clf__max_depth':              [2, 3, 4, 5],
               'clf__subsample':              [0.6, 0.8, 1.0],
               'clf__min_impurity_decrease':  [0.0, 0.001]}
        nn = {'clf__hidden_layer_sizes': [(64,), (128,), (64, 32)],
              'clf__alpha':              [1e-4, 1e-3]}
    else:
        rf = {'clf__n_estimators':    [200, 500, 1000],
              'clf__max_depth':        [5, 10, 20, None],
              'clf__min_samples_leaf': [1, 2, 4],
              'clf__max_features':     ['sqrt', 'log2']}
        gbc = {'clf__n_estimators':          [200, 500, 1000],
               'clf__learning_rate':          [0.01, 0.05, 0.1],
               'clf__max_depth':              [3, 4, 5],
               'clf__subsample':              [0.6, 0.8, 1.0],
               'clf__min_impurity_decrease':  [0.0, 0.001, 0.01]}
        nn = {'clf__hidden_layer_sizes': [(128,), (256,), (128, 64), (256, 128)],
              'clf__alpha':              [1e-5, 1e-4, 1e-3]}
    return {
        'rf':  (RandomForestClassifier(class_weight='balanced', random_state=42), rf),
        'gbc': (GradientBoostingClassifier(random_state=42), gbc),
        'nn':  (MLPClassifier(max_iter=1000, random_state=42), nn),
    }


# --- 4. QISKIT UTILITIES ---

# Builds a GPU-accelerated AerSimulator wrapped in a V1 BackendSampler.
def build_sampler():
    from qiskit_aer import AerSimulator
    from qiskit.primitives import BackendSampler
    try:
        backend = AerSimulator(method='statevector', device='GPU', cuStateVec_enable=True)
    except Exception:
        backend = AerSimulator(method='statevector')
    return BackendSampler(backend=backend)


# Returns fresh (untrained) feature map and ansatz objects for the given vqc label.
def make_vqc_circuits(q_bits, label):
    if label == 'zf_ra1_linear':
        return ZFeatureMap(q_bits),          RealAmplitudes(q_bits, reps=1, entanglement='linear')
    if label == 'zf_ra2_linear':
        return ZFeatureMap(q_bits),          RealAmplitudes(q_bits, reps=2, entanglement='linear')
    if label == 'zzf_ra1_full':
        return ZZFeatureMap(q_bits, reps=1), RealAmplitudes(q_bits, reps=1, entanglement='full')
    if label == 'zzf_ra2_linear':
        return ZZFeatureMap(q_bits, reps=2), RealAmplitudes(q_bits, reps=1, entanglement='linear')
    raise ValueError(f"Unknown vqc label: {label}")


# --- 5. UNIFIED OUTER EVALUATION SPLIT ---

# Returns (train_idx, val_idx, test_idx) using a split protocol determined by dataset size.
def get_outer_split(df, y, groups, tc, N):
    rng     = np.random.default_rng(42)
    all_idx = np.arange(N)
    empty   = np.array([], dtype=int)

    if tc['tier'] == 'critical':
        tr, te = train_test_split(all_idx, test_size=0.20, stratify=y, random_state=42)
        return tr, empty, te

    if tc['tier'] == 'large':
        # Scaffold 70/15/15 split for large datasets.
        uniq  = np.unique(groups)
        shuf  = rng.permutation(uniq)
        n_te  = max(1, round(len(shuf) * 0.15))
        n_val = max(1, round(len(shuf) * 0.15))
        te_sc  = set(shuf[:n_te])
        val_sc = set(shuf[n_te : n_te + n_val])
        tr_sc  = set(shuf[n_te + n_val:])
        return (all_idx[np.isin(groups, list(tr_sc))],
                all_idx[np.isin(groups, list(val_sc))],
                all_idx[np.isin(groups, list(te_sc))])

    # Scaffold GroupShuffleSplit 80/20 for all other tiers.
    gss    = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr, te = next(gss.split(df, y, groups=groups))
    return tr, empty, te


# --- 6. INNER CV FACTORY ---

# Returns (cv_object, use_groups) for the inner hyperparameter selection loop.
def _make_inner_cv(tc, y_tr, groups_tr):
    n_uniq = len(np.unique(groups_tr))
    if tc['tier'] == 'critical':
        return (RepeatedStratifiedKFold(n_splits=5,
                                        n_repeats=tc['val_repeats'],
                                        random_state=42),
                False)
    if HAS_SGKF and n_uniq >= 3:
        return StratifiedGroupKFold(n_splits=min(3, n_uniq)), True
    return (StratifiedKFold(n_splits=min(3, max(2, n_uniq)),
                            shuffle=True, random_state=42),
            False)


# --- 7. CLASSICAL MODEL TRAINING ---

def nested_cv_train_test(model, param_grid, df, y, groups, train_idx, tc, preprocessor):
    # True nested CV: inner loop selects hyperparameters within train_idx; best model refit on full train_idx.
    # Returns: prep_final (fitted ColumnTransformer), model_final (fitted estimator),
    #          best_params (dict with clf__ prefix), best_score (float inner-CV PR-AUC).
    X_tr      = df.iloc[train_idx].reset_index(drop=True)
    y_tr      = y[train_idx]
    groups_tr = groups[train_idx]

    inner_cv, use_groups = _make_inner_cv(tc, y_tr, groups_tr)
    clean_grid = {k.replace('clf__', ''): v for k, v in param_grid.items()}

    # Materialise all splits once; generators are consumed after a single pass.
    all_splits = list(
        inner_cv.split(X_tr, y_tr, groups=groups_tr) if use_groups
        else inner_cv.split(X_tr, y_tr)
    )

    best_score  = -np.inf
    best_params = {k: v[0] for k, v in clean_grid.items()}
    for params in ParameterGrid(clean_grid):
        fold_scores = []
        for in_tr_i, in_val_i in all_splits:
            if len(np.unique(y_tr[in_val_i])) < 2:
                continue
            prep_in   = clone(preprocessor)
            Xin_tr_p  = prep_in.fit_transform(X_tr.iloc[in_tr_i])
            Xin_val_p = prep_in.transform(X_tr.iloc[in_val_i])
            m = clone(model)
            m.set_params(**params)
            m.fit(Xin_tr_p, y_tr[in_tr_i])
            fold_scores.append(
                average_precision_score(y_tr[in_val_i],
                                        m.predict_proba(Xin_val_p)[:, 1])
            )
        if fold_scores:
            s = np.mean(fold_scores)
            if s > best_score:
                best_score, best_params = s, params

    # Refit on the full training partition with the best hyperparameter combination.
    prep_final  = clone(preprocessor)
    X_tr_p      = prep_final.fit_transform(X_tr)
    model_final = clone(model)
    model_final.set_params(**best_params)
    model_final.fit(X_tr_p, y_tr)
    return prep_final, model_final, {f'clf__{k}': v for k, v in best_params.items()}, best_score


def large_tier_val_test(model, param_grid, df, y, train_idx, val_idx, test_idx, preprocessor):
    # Hyperparameter selection on the 15% validation scaffold partition; refit on train+val; evaluate on test.
    # Returns: y_pred (np.ndarray), y_prob (np.ndarray), best_params (dict with clf__ prefix).
    X_tr,  y_tr  = df.iloc[train_idx], y[train_idx]
    X_val, y_val = df.iloc[val_idx],   y[val_idx]
    X_te         = df.iloc[test_idx]
    clean_grid   = {k.replace('clf__', ''): v for k, v in param_grid.items()}

    prep_s  = clone(preprocessor)
    Xtr_p   = prep_s.fit_transform(X_tr)
    Xval_p  = prep_s.transform(X_val)

    best_score  = -np.inf
    best_params = {k: v[0] for k, v in clean_grid.items()}
    for params in ParameterGrid(clean_grid):
        m = clone(model)
        m.set_params(**params)
        m.fit(Xtr_p, y_tr)
        if len(np.unique(y_val)) >= 2:
            s = average_precision_score(y_val, m.predict_proba(Xval_p)[:, 1])
            if s > best_score:
                best_score, best_params = s, params

    # Combine train and val partitions, refit, then evaluate on test.
    X_tv   = pd.concat([X_tr, X_val]).reset_index(drop=True)
    y_tv   = np.concatenate([y_tr, y_val])
    prep_f = clone(preprocessor)
    mf     = clone(model)
    mf.set_params(**best_params)
    mf.fit(prep_f.fit_transform(X_tv), y_tv)
    Xte_p   = prep_f.transform(X_te)
    y_prob  = mf.predict_proba(Xte_p)[:, 1]
    y_pred  = (y_prob >= 0.5).astype(int)
    return y_pred, y_prob, {f'clf__{k}': v for k, v in best_params.items()}


# --- 8. MAIN BENCHMARK FUNCTION ---

def run_target_benchmark(target_name, full_df, results_dir, restrict_thresh=None):
    df_t = full_df[full_df['protein'] == target_name].copy().reset_index(drop=True)
    N    = len(df_t)
    if N == 0:
        print(f"!! Skipping {target_name}: N=0 !!"); return
    print(f"\n{'#'*80}\nTARGET: {target_name}  (N={N})\n{'#'*80}")

    PHYSICO  = ['MW', 'LogP', 'TPSA', 'LabuteASA', 'HBD', 'HBA', 'RotatableBonds', 'RingCount']
    ecfp_cols = [c for c in df_t.columns if c.startswith('ECFP4_')]

    # Configure tier and build the feature preprocessor.
    tc = get_tier_config(target_name, N)
    phys_proc = (
        Pipeline([('sc', StandardScaler()), ('pca', PCA(n_components=0.95))])
        if tc['phys_pca'] else StandardScaler()
    )
    ecfp_pipe = Pipeline([
        ('vf',     VarianceThreshold(threshold=tc['vf_thresh'])),
        ('reduce', tc['ecfp'])
    ])
    preprocessor = ColumnTransformer([
        ('physico', phys_proc, PHYSICO),
        ('ecfp',    ecfp_pipe, ecfp_cols),
    ])

    # Scaffold groups are computed once per target and reused across all thresholds.
    groups = get_scaffold_groups(df_t['SMILES'].values)

    for thresh in get_dynamic_thresholds(df_t['pIC50']):
        if restrict_thresh is not None and float(thresh) != float(restrict_thresh):
            continue

        y       = (df_t['pIC50'] >= thresh).astype(int).values
        n_act   = int(np.sum(y == 1))
        n_inact = int(np.sum(y == 0))
        if min(n_act, n_inact) < 5:
            print(f"  [skip] thresh={thresh}: class balance {n_act}/{n_inact} insufficient")
            continue
        print(f"\n  ── thresh={thresh}  actives={n_act}  inactives={n_inact} ──")

        # Stratified subsampling caps dataset size for computationally expensive models.
        MAX_CAP   = 1000
        current_N = len(df_t)
        if current_N > MAX_CAP:
            print(f"  [Downsampling] Applying stratified subsampling to {MAX_CAP} samples.")
            sss_down = StratifiedShuffleSplit(n_splits=1, train_size=MAX_CAP, random_state=42)
            sub_idx, _ = next(sss_down.split(df_t, y))
            df_current    = df_t.iloc[sub_idx].reset_index(drop=True)
            y_current     = y[sub_idx]
            groups_current = groups[sub_idx]
            current_N     = MAX_CAP
            print(f"  [Downsampled] {int(np.sum(y_current==1))} actives, {int(np.sum(y_current==0))} inactives")
        else:
            df_current     = df_t
            y_current      = y
            groups_current = groups

        # Outer split is fixed and shared across all models for directly comparable metrics.
        train_idx, val_idx, test_idx = get_outer_split(df_current, y_current, groups_current, tc, current_N)
        if len(test_idx) < 5 or len(np.unique(y_current[test_idx])) < 2:
            print(f"  [skip] thresh={thresh}: test partition too small or single-class after scaffold split")
            continue

        y_test = y_current[test_idx]

        # Build evaluation protocol string for metadata.
        if tc['tier'] == 'critical':
            ep = "stratified_random_80_20"
        elif tc['tier'] == 'large':
            ep = "scaffold_70_15_15"
        else:
            ep = "scaffold_GroupShuffleSplit_80_20"

        meta_base = dict(
            eval_protocol    = ep,
            n_train          = int(len(train_idx)),
            n_val            = int(len(val_idx)),
            n_test           = int(len(test_idx)),
            n_test_actives   = int(np.sum(y_test == 1)),
            n_test_inactives = int(np.sum(y_test == 0)),
            tier             = tc['tier'],
        )

        # Classical models: one nested-CV run per model per threshold.
        for name, (model, grid) in get_model_grids(tc['tier']).items():
            print(f"    [{name}]", end=' ', flush=True)
            mem0, _ = get_resource_usage()
            t0      = time.time()
            try:
                if tc['tier'] == 'large':
                    y_pred, y_prob, best_p = large_tier_val_test(
                        model, grid, df_current, y_current,
                        train_idx, val_idx, test_idx, preprocessor
                    )
                else:
                    prep_f, model_f, best_p, _ = nested_cv_train_test(
                        model, grid, df_current, y_current, groups_current,
                        train_idx, tc, preprocessor
                    )
                    X_te_p = prep_f.transform(
                        df_current.iloc[test_idx].reset_index(drop=True)
                    )
                    y_prob = model_f.predict_proba(X_te_p)[:, 1]
                    y_pred = (y_prob >= 0.5).astype(int)
                mem1, cpu1 = get_resource_usage()
                m = compute_metrics(y_test, y_pred, y_prob)
                m.update(meta_base)
                m.update(dict(runtime_sec=round(time.time() - t0, 2),
                              mem_mb=max(mem1 - mem0, 0),
                              cpu_pct=cpu1,
                              best_params=best_p))
                save_metadata(target_name, thresh, name, m, results_dir)
                print(f"ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}")
            except Exception as e:
                print(f"ERROR: {e}")
                import traceback; traceback.print_exc()

        # Quantum models: evaluated on the same test_idx as classical models.
        print(f"    [Quantum]", end=' ', flush=True)
        try:
            sampler = build_sampler()
            fid     = ComputeUncompute(sampler=sampler)
            q       = tc['q_bits']

            # Fit quantum preprocessor on train_idx only.
            q_prep  = clone(preprocessor)
            Xp_tr   = q_prep.fit_transform(df_current.iloc[train_idx].reset_index(drop=True))
            Xp_te   = q_prep.transform(df_current.iloc[test_idx].reset_index(drop=True))

            # PCA to q dimensions then scale to [0, π] for qubit encoding.
            pca_q    = PCA(n_components=q)
            scaler_q = MinMaxScaler(feature_range=(0, np.pi))
            Xq_tr    = scaler_q.fit_transform(pca_q.fit_transform(Xp_tr))
            Xq_te    = scaler_q.transform(pca_q.transform(Xp_te))
            yq_tr    = y_current[train_idx]

            # QSVM: subsample since kernel matrix computation is O(N²).
            QSVC_CAP = 1000
            if len(Xq_tr) > QSVC_CAP:
                sss       = StratifiedShuffleSplit(n_splits=1, train_size=QSVC_CAP, random_state=42)
                sub_i, _  = next(sss.split(Xq_tr, yq_tr))
                Xqsvc_tr  = Xq_tr[sub_i];  yqsvc_tr = yq_tr[sub_i]
            else:
                Xqsvc_tr  = Xq_tr;          yqsvc_tr = yq_tr

            # Inner validation split shared by QSVM and VQC config selection.
            Xi_tr, Xi_val, yi_tr, yi_val = train_test_split(
                Xqsvc_tr, yqsvc_tr, test_size=0.25, stratify=yqsvc_tr, random_state=0
            )

            t_qs    = time.time()
            mem_qs0, _ = get_resource_usage()

            # Compute all kernel matrices once to avoid redundant circuit evaluations.
            q_kern   = FidelityQuantumKernel(feature_map=ZZFeatureMap(q, reps=2), fidelity=fid)
            K_ii_tr  = q_kern.evaluate(Xi_tr)
            K_ii_val = q_kern.evaluate(Xi_val, Xi_tr)
            K_full   = q_kern.evaluate(Xqsvc_tr)
            K_test   = q_kern.evaluate(Xq_te, Xqsvc_tr)

            # Grid search over C using precomputed kernel matrices.
            best_C  = 1.0;  best_qs = -np.inf
            for C_val in [0.1, 1.0, 10.0, 100.0]:
                svc_c = ClassicalSVC(kernel='precomputed', probability=True,
                                     C=C_val, random_state=42)
                svc_c.fit(K_ii_tr, yi_tr)
                if len(np.unique(yi_val)) >= 2:
                    s = average_precision_score(yi_val, svc_c.predict_proba(K_ii_val)[:, 1])
                    if s > best_qs:
                        best_qs, best_C = s, C_val

            # Refit QSVM on full subsampled training set with best C.
            qsvc_f = ClassicalSVC(kernel='precomputed', probability=True,
                                   C=best_C, random_state=42)
            qsvc_f.fit(K_full, yqsvc_tr)
            yp_q    = qsvc_f.predict(K_test)
            yprob_q = qsvc_f.predict_proba(K_test)[:, 1]
            mem_qs1, cpu_qs1 = get_resource_usage()

            m_qs = compute_metrics(y_test, yp_q, yprob_q)
            m_qs.update(meta_base)
            m_qs.update(dict(
                runtime_sec = round(time.time() - t_qs, 2),
                mem_mb      = max(mem_qs1 - mem_qs0, 0),
                cpu_pct     = cpu_qs1,
                best_params = {'C': best_C, 'feature_map': f'ZZFeatureMap_reps2_{q}q'},
                n_qsvc_train= int(len(Xqsvc_tr)),
                qsvc_subset = bool(len(yq_tr) > QSVC_CAP),
            ))
            save_metadata(target_name, thresh, "QSVM", m_qs, results_dir)
            print(f"QSVM ROC={m_qs['roc_auc']:.3f}", end='  ')

            t_vq    = time.time()
            mem_vq0, _ = get_resource_usage()

            # VQC: separate subset cap from QSVM.
            VQC_CAP = 500
            if len(Xq_tr) > VQC_CAP:
                sss2      = StratifiedShuffleSplit(n_splits=1, train_size=VQC_CAP, random_state=42)
                vsub_i, _ = next(sss2.split(Xq_tr, yq_tr))
                Xvqc_tr   = Xq_tr[vsub_i];  yvqc_tr = yq_tr[vsub_i]
            else:
                Xvqc_tr   = Xq_tr;            yvqc_tr = yq_tr

            Xvi_tr, Xvi_val, yvi_tr, yvi_val = train_test_split(
                Xvqc_tr, yvqc_tr, test_size=0.25, stratify=yvqc_tr, random_state=0
            )

            # Select best VQC circuit configuration via inner validation.
            best_lbl   = VQC_LABELS[0]
            best_vqc_s = -np.inf
            for lbl in VQC_LABELS:
                try:
                    fm, ans = make_vqc_circuits(q, lbl)
                    vqc_v   = VQC(feature_map=fm, ansatz=ans,
                                  optimizer=SPSA(maxiter=100), sampler=sampler)
                    vqc_v.fit(Xvi_tr, yvi_tr)
                    if len(np.unique(yvi_val)) >= 2:
                        s = average_precision_score(yvi_val, vqc_v.predict_proba(Xvi_val)[:, 1])
                        if s > best_vqc_s:
                            best_vqc_s, best_lbl = s, lbl
                except Exception as ev:
                    print(f"\n      [VQC inner {lbl}] {ev}")

            # Refit VQC on full subset using fresh circuits for the winning configuration.
            fm_f, ans_f = make_vqc_circuits(q, best_lbl)
            vqc_f = VQC(feature_map=fm_f, ansatz=ans_f,
                        optimizer=SPSA(maxiter=100), sampler=sampler)
            try:
                vqc_f.fit(Xvqc_tr, yvqc_tr)
            except ValueError as ev:
                vqc_f.fit(Xvqc_tr, yvqc_tr.reshape(-1, 1))

            yp_v    = vqc_f.predict(Xq_te)
            yprob_v = vqc_f.predict_proba(Xq_te)[:, 1]
            mem_vq1, cpu_vq1 = get_resource_usage()

            m_vq = compute_metrics(y_test, yp_v, yprob_v)
            m_vq.update(meta_base)
            m_vq.update(dict(
                runtime_sec = round(time.time() - t_vq, 2),
                mem_mb      = max(mem_vq1 - mem_vq0, 0),
                cpu_pct     = cpu_vq1,
                best_params = best_lbl,
                n_vqc_train = int(len(Xvqc_tr)),
                vqc_subset  = bool(len(yq_tr) > VQC_CAP),
            ))
            save_metadata(target_name, thresh, "VQC", m_vq, results_dir)
            print(f"VQC ROC={m_vq['roc_auc']:.3f}")

        except Exception as e:
            print(f"\n  ! Quantum block error on {target_name} @ {thresh}: {e}")
            import traceback; traceback.print_exc()


# --- 9. ENTRY POINT ---

if __name__ == "__main__":
    if len(sys.argv) >= 3:
        target_name   = sys.argv[1]
        target_thresh = float(sys.argv[2])
        run_target_benchmark(target_name, result_df, BASE_DIR, restrict_thresh=target_thresh)
    else:
        print("Usage: python main.py <TARGET_NAME> <THRESHOLD>")