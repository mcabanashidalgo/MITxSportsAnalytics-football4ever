"""Task 3 study: can a shot or a foul in the next 30 s be called with more than 50% confidence?

Scoring: +3 right, -1 wrong, 0 abstain, so "yes" pays 4p - 1, "no" pays 3 - 4p and abstaining never pays;
"yes" is worth calling only where P(event) > 0.5. This script
  1. builds one example per second of play that meets the official Task 3 rule (1,000 in-play frames
     before the cutoff), with football features available at the cutoff and the official labels;
  2. measures shot and foul rates in the most promising game states;
  3. runs a nested leave-one-match-out test of a "selective yes" rule: inside each fold the call threshold
     is chosen on the five training matches only (never, if no threshold gains points there);
  4. measures foul timing against the ball going dead and shot timing against the kick.
Usage: python pipeline/event_analysis.py --data WORK/data --out results/event_analysis.json
"""
import argparse, glob, json, warnings
import numpy as np
warnings.filterwarnings('ignore')
FPS=25
TYPES=['Play','TacklingGame','BallClaiming','OtherBallAction','ShotAtGoal','Foul','CornerKick','FreeKick','ThrowIn','Caution','GoalKick']
def direction(home, away):
    def side(P):
        med=np.nanmedian(P[...,0],axis=0); med=med[np.isfinite(med)]
        k=np.argmax(np.abs(med)); return np.sign(med[k])
    sh=side(home); sa=side(away)
    return -sh if sh!=0 else sa   # home defends sh side -> attacks -sh
def feats(z, c, dirh, half):
    t=z['time']; a=z['active']; ball=z['ball']; home=z['home']; away=z['away']; poss=z['possession']
    T=t[c]; f={}
    p=int(poss[c]) if poss[c] in (1,2) else 1
    s = dirh if p==1 else -dirh   # attack sign for team on ball
    own, opp = (home, away) if p==1 else (away, home)
    bx=ball[c,0]*s; by=ball[c,1]
    f['ball_x_att']=bx; f['ball_y_abs']=abs(by); f['dist_goal']=np.hypot(52.5-bx,by)
    f['in_box']=float(bx>36 and abs(by)<20.16)
    v=(ball[c]-ball[c-5])/0.2; f['ball_speed']=np.hypot(*v); f['ball_vx_att']=v[0]*s
    ox=own[c,:,0]*s; px=opp[c,:,0]*s
    f['att_final_third']=np.nansum(ox>17.5); f['att_in_box']=np.nansum((ox>36)&(np.abs(own[c,:,1])<20.16))
    f['def_in_box']=np.nansum((px>36)&(np.abs(opp[c,:,1])<20.16))
    dop=np.hypot(*(opp[c]-ball[c]).T); dow=np.hypot(*(own[c]-ball[c]).T)
    f['near_opp']=np.nanmin(dop); f['opp_5m']=np.nansum(dop<5); f['own_10m']=np.nansum(dow<10)
    allp=np.concatenate([home,away],1)
    sp=lambda k: np.nanmean(np.hypot(*(allp[k]-allp[k-5]).transpose(2,0,1)),axis=-1)/0.2 if False else np.nanmean(np.hypot(*(allp[k]-allp[k-5]).T),axis=0)/0.2
    s0=np.nanmean(np.hypot(*(allp[c]-allp[c-5]).T))/0.2; s1=np.nanmean(np.hypot(*(allp[c-25]-allp[c-30]).T))/0.2
    f['mean_speed']=s0; f['speed_drop']=s1-s0
    for w in (5,10,20,40):
        bxs=ball[c-w*FPS+1:c+1,0]*s; f[f'ball_x_att_{w}s']=np.nanmean(bxs); f[f'final3_frac_{w}s']=np.nanmean(bxs>17.5)
    # spell, possession
    dead=np.where(~a[:c+1])[0]; f['spell_s']=T-(t[dead[-1]] if len(dead) else 0)
    pc=poss[max(0,c-750):c+1]; f['poss_changes_30s']=np.sum((pc[1:]!=pc[:-1])&(pc[1:]>0)&(pc[:-1]>0))
    ch=np.where(poss[:c+1]!=p)[0]; f['poss_spell_s']=T-(t[ch[-1]] if len(ch) else 0)
    # events available
    ty=z['event_type']; ea=z['event_available_time']; et=z['event_time']; ok=ea<=T
    for k in TYPES:
        e=et[ok&(ty==k)]
        for w in (10,30,90):
            f[f'n_{k}_{w}s']=np.sum(e>T-w)
        f[f'since_{k}']=min(T-e.max(),600) if len(e) else 600
        f[f'rate_{k}']=len(e)/max(T/60,5)
    # team-specific: shots/fouls by team on ball
    side=z['_side']; xg=z['_xg']; pbox=z['_pbox']
    mine=ok&(side==p); theirs=ok&(side==3-p)
    sh=ty=='ShotAtGoal'; pl=ty=='Play'
    f['team_shots']=np.sum(mine&sh); f['opp_shots']=np.sum(theirs&sh); f['team_xg']=np.nansum(xg[mine&sh]); f['opp_xg']=np.nansum(xg[theirs&sh])
    f['team_shot_rate']=f['team_shots']/max(T/60,10)
    for w in (30,60,180):
        f[f'team_box_passes_{w}s']=np.sum(mine&pl&pbox&(et>T-w)); f[f'team_plays_{w}s']=np.sum(mine&pl&(et>T-w))
    pw=poss[max(0,c-7500):c+1]; f['team_poss_5min']=np.mean(pw==p)
    bxs=ball[max(0,c-7500):c+1,0]*s; f['territory_5min']=np.nanmean(bxs)
    f['half']=half; f['clock']=T/60
    return f
def labels(z,c):
    T=z['time'][c]; ty=z['event_type']; et=z['event_time']
    sh=et[ty=='ShotAtGoal']; fo=et[ty=='Foul']
    return int(np.any((sh>T)&(sh<=T+30))), int(np.any((fo>T)&(fo<=T+30)))


def build(D):
    out={}
    for m in sorted(glob.glob(D+'/J*')):
        mid=m.split('/')[-1]; man=json.load(open(m+'/manifest.json')); X=[];Y=[];O=[]
        for hi,h in enumerate(('firstHalf','secondHalf')):
            z=dict(np.load(f'{m}/{h}.npz',allow_pickle=True)); a=z['active']; cs=np.r_[0,np.cumsum(~a)]
            dirh=direction(z['home'],z['away'])
            hid=set(z['home_ids'].tolist()); aid=set(z['away_ids'].tolist()); club={}
            A=[json.loads(x) if x else {} for x in z['event_attributes']]
            for q in A:
                if 'Player' in q and 'Team' in q:
                    club[q['Team']]=1 if q['Player'] in hid else (2 if q['Player'] in aid else club.get(q['Team'],0))
            z['_side']=np.array([club.get(q.get('Team',q.get('TeamFouler','')),0) for q in A])
            z['_xg']=np.array([float(q.get('xG','nan')) for q in A]); z['_pbox']=np.array([q.get('PenaltyBox')=='true' for q in A])
            off=set(w['cutoff_index'] for w in man['windows']['task3'] if w['half']==h)
            for c in range(999,len(a)):
                if not ((c%25==0 or c in off) and cs[c+1]-cs[c-999]==0): continue
                if z['time'][c]+30>z['time'][-1] and c not in off: continue
                X.append(feats(z,c,dirh,hi)); Y.append(labels(z,c)); O.append(c in off)
        names=list(X[0]); out[mid]=dict(X=np.array([[x[n] for n in names] for x in X],float),Y=np.array(Y),off=np.array(O))
        print(mid,len(X),'moments,',sum(O),'official windows',flush=True)
    return names,out

def timing(D):
    fd=[];sl=[]
    for f in glob.glob(D+'/J*/*Half.npz'):
        z=np.load(f,allow_pickle=True); t=z['time']; a=z['active']; ty=z['event_type']; et=z['event_time']; F=len(t)
        sp=np.r_[0,np.hypot(*np.diff(z['ball'],axis=0).T)/0.04]
        for e in et[ty=='Foul']:
            i=np.searchsorted(t,e)
            if i>=F: continue
            j=i+np.argmax(~a[i:]) if (~a[i:]).any() else F-1
            fd.append((t[min(j,F-1)]-e, bool(a[i])))
        for e in et[ty=='ShotAtGoal']:
            i=np.searchsorted(t,e); lo,hi=max(1,i-50),min(F-1,i+50); k=lo+np.argmax(np.r_[0,np.diff(sp[lo:hi])]); sl.append(t[k]-e)
    fd=np.array(fd); return {'fouls':len(fd),'foul_to_ball_dead_s_percentiles_10_50_90':np.percentile(fd[:,0],[10,50,90]).round(2).tolist(),
        'share_fouls_logged_while_ball_in_play':round(float(fd[:,1].mean()),3),'shot_kick_minus_logged_time_s_median':round(float(np.median(sl)),2)}

def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score
    ap=argparse.ArgumentParser(); ap.add_argument('--data',required=True); ap.add_argument('--out',required=True); A=ap.parse_args()
    names,d=build(A.data); M=sorted(d); col=lambda k: names.index(k)
    X=np.vstack([d[m]['X'] for m in M]); Y=np.vstack([d[m]['Y'] for m in M]); O=np.concatenate([d[m]['off'] for m in M])
    G=np.concatenate([[i]*len(d[m]['Y']) for i,m in enumerate(M)])
    c=lambda k: X[:,col(k)]
    states={'all moments':np.ones(len(Y),bool),'ball in the final third':c('ball_x_att')>17.5,'ball in the box':c('in_box')==1,
            '3+ attackers in the box':c('att_in_box')>=3,'4+ attackers in the box':c('att_in_box')>=4,
            'tackle in the last 2 s':c('since_TacklingGame')<2,'players braking (speed drop > 1 m/s)':c('speed_drop')>1,'3+ opponents within 5 m of the ball':c('opp_5m')>=3}
    R={'moments':int(len(Y)),'official_windows':int(O.sum()),'states':{}}
    for k,v in states.items():
        R['states'][k]={'n':int(v.sum()),'shot_rate':round(float(Y[v,0].mean()),3),'foul_rate':round(float(Y[v,1].mean()),3),
                        'shot_rate_by_match':[round(float(Y[v&(G==g),0].mean()),2) if (v&(G==g)).any() else None for g in range(len(M))]}
    core=['ball_x_att','att_in_box','def_in_box','att_final_third','ball_x_att_10s','final3_frac_20s','dist_goal','opp_5m','near_opp','mean_speed',
          'speed_drop','since_ShotAtGoal','spell_s','team_shot_rate','team_xg','team_box_passes_60s','team_poss_5min','since_TacklingGame','n_TacklingGame_10s']
    cols=[col(k) for k in core]; mk=lambda: make_pipeline(StandardScaler(),LogisticRegression(C=0.05,max_iter=3000))
    def fp(tr,te,j):
        m=mk(); m.fit(np.vstack([d[k]['X'][:,cols] for k in tr]),np.concatenate([d[k]['Y'][:,j] for k in tr])); return m.predict_proba(d[te]['X'][:,cols])[:,1]
    gain=lambda p,y,tau: int(np.sum(np.where(p>tau,np.where(y==1,3,-1),np.where(y==0,3,-1)))-np.sum(np.where(y==0,3,-1)))
    TAUS=[0.5,0.55,0.6,0.65,0.7,0.8,1.01]; R['nested_selective_yes']={}
    for j,ev in enumerate(('shot','foul')):
        go=ga=calls=hits=0; taus=[]; P=[];Yo=[];aucw=[]
        for te in M:
            tr=[k for k in M if k!=te]; oof={k:fp([q for q in tr if q!=k],k,j) for k in tr}
            tau=max(TAUS,key=lambda t:(sum(gain(oof[k],d[k]['Y'][:,j],t) for k in tr),t)); taus.append(tau)
            p=fp(tr,te,j); y=d[te]['Y'][:,j]; o=d[te]['off']
            go+=gain(p[o],y[o],tau); ga+=gain(p,y,tau); calls+=int(np.sum(p[o]>tau)); hits+=int(np.sum((p[o]>tau)&(y[o]==1)))
            P.append(p[o]); Yo.append(y[o]); aucw.append(roc_auc_score(y,p))
        p=np.concatenate(P); y=np.concatenate(Yo)
        R['nested_selective_yes'][ev]={'thresholds_chosen':['never' if t>1 else t for t in taus],'official_gain_vs_no':go,'yes_calls':calls,'yes_right':hits,
            'all_moments_gain_vs_no':ga,'heldout_auc_official':round(float(roc_auc_score(y,p)),3),'heldout_auc_within_match_mean':round(float(np.mean(aucw)),3),
            'max_heldout_probability':round(float(p.max()),2),'points_always_no':int(np.sum(np.where(y==0,3,-1))),'points_max_possible':3*len(y)}
        print(ev,R['nested_selective_yes'][ev],flush=True)
    R['timing']=timing(A.data); print(R['timing'])
    json.dump(R,open(A.out,'w'),indent=1)

if __name__=='__main__':
    main()
