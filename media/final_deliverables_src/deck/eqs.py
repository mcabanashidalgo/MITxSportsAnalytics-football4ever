import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'mathtext.fontset': 'cm'})
C = '#EDF0F3'
E = {
 'voronoi': r'$c_H(t)=\frac{1}{|\Pi|}\sum_{i\in H}\left|V_i(t)\cap\Pi\right|,\quad V_i=\{z:\ \|z-x_i\|\leq\|z-x_j\|\ \forall j\}$',
 'hazard': r'$\hat p_h=\Pr\left[\,\mathrm{team}_{t+h}=\mathrm{team}_t\mid x_t\right],\quad h\in\mathcal{H}\ (14\ \mathrm{horizons})$',
 'ramp': r'$q(\tau)=\min\left\{1,\ \hat p(\tau)+0.30\,\tau/40\right\},\qquad n^*=\mathrm{round}\left(0.75\,\hat m+0.25\cdot 2\right)$',
 'control': r'$\hat c(t+h)=c(t)+k(h)\cdot\frac{1}{2}\sum_{j=1}^{2}\hat\Delta_j(h),\qquad \hat\Delta_j=\arg\min_\Delta\ \mathbb{E}\,|\,c(t+h)-c(t)-\Delta\,|$',
 'shrink': r'$k=(0.88,\ 0.64,\ 0.64,\ 0.76)\ \mathrm{per\ 10\,s\ band,\ fitted\ on\ out\!-\!of\!-\!fold\ forecasts}$',
 'decision': r'$\mathbb{E}[\mathrm{yes}]=4p-1,\quad \mathbb{E}[\mathrm{no}]=3-4p,\quad \mathbb{E}[\mathrm{abstain}]=0\ \Rightarrow\ \mathrm{yes}\ \Leftrightarrow\ p>\frac{1}{2}$',
 'logit': r'$p=\mathrm{iso}\left(\sigma(\beta^\top x_t)\right),\quad \hat\beta=\arg\min_\beta\ \ell(\beta)+\frac{1}{2C}\|\beta\|^2$',
 'effort': r'$\mathrm{effort}_{40}(t)=\frac{1}{N}\sum_{i=1}^{N}\int_{t-40}^{t}|a_i(s)|\,ds$',
 'f1': r'$\mathrm{macro}\ F_1=\frac{1}{2}\sum_{k\in\{H,A\}}\frac{2TP_k}{2TP_k+FP_k+FN_k}$',
}
import sys
for k, v in E.items():
    if len(sys.argv) > 1 and k not in sys.argv[1:]:
        continue
    f = plt.figure(figsize=(12, 1)); f.text(0, 0.5, v, fontsize=30, color=C, va='center')
    f.savefig(f'eq/{k}.png', dpi=200, transparent=True, bbox_inches='tight', pad_inches=0.05); plt.close(f)
print('ok')
