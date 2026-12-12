"""Export a fitted HistGradientBoosting model into flat arrays read by f4e_lib.Forest."""
import numpy as np
def export(model, prefix):
    preds = [p[0] for p in model._predictors]
    feat, thr, left, right, leaf, val, mleft, root = [], [], [], [], [], [], [], []
    off = 0; depth = 0
    for p in preds:
        nd = p.nodes; n = len(nd)
        assert not nd['is_categorical'].any()
        feat.append(nd['feature_idx'].astype(np.int32)); thr.append(nd['num_threshold'].astype(np.float64))
        left.append(np.where(nd['is_leaf'], 0, nd['left'] + off).astype(np.int32) + np.where(nd['is_leaf'], np.arange(n) + off, 0).astype(np.int32))
        right.append(np.where(nd['is_leaf'], 0, nd['right'] + off).astype(np.int32) + np.where(nd['is_leaf'], np.arange(n) + off, 0).astype(np.int32))
        leaf.append(nd['is_leaf'].astype(bool)); val.append(np.where(nd['is_leaf'], nd['value'], 0.0).astype(np.float64))
        mleft.append(nd['missing_go_to_left'].astype(bool)); root.append(off)
        depth = max(depth, int(nd['depth'].max())); off += n
    base = float(np.ravel(model._baseline_prediction)[0])
    return {prefix + 'feat': np.concatenate(feat), prefix + 'thr': np.concatenate(thr), prefix + 'left': np.concatenate(left),
            prefix + 'right': np.concatenate(right), prefix + 'leaf': np.concatenate(leaf), prefix + 'val': np.concatenate(val),
            prefix + 'mleft': np.concatenate(mleft), prefix + 'root': np.array(root, np.int64), prefix + 'base': np.array(base),
            prefix + 'depth': np.array(depth)}
if __name__ == '__main__':
    import sys, sklearn
    import f4e_lib as L
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    rng = np.random.default_rng(0); X = rng.normal(size=(3000, 8)); X[rng.random(X.shape) < 0.1] = np.nan
    y = (np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]) ** 2 + rng.normal(size=3000) > 1).astype(int)
    c = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, random_state=0).fit(X, y)
    r = HistGradientBoostingRegressor(loss='absolute_error', max_iter=60, random_state=0).fit(X, np.nan_to_num(X[:, 2]) * 3)
    fc = L.Forest(export(c, 'c_'), 'c_'); fr = L.Forest(export(r, 'r_'), 'r_')
    print('sklearn', sklearn.__version__, '| classifier max |diff|', np.abs(L.sigmoid(fc.raw(X)) - c.predict_proba(X)[:, 1]).max(),
          '| regressor max |diff|', np.abs(fr.raw(X) - r.predict(X)).max())
