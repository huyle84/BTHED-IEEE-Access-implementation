import json, matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6, 'pdf.fonttype': 42,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False})
r = json.load(open('results.json'))
C = ['#257de0', '#f47230', '#00b894']; M = ['o', 's', '^']
fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.35))
a = ax[0]
series = [('exp', 'random', 'exponential, random $S$'), ('weibull', 'random', 'Weibull, random $S$'),
          ('weibull', 'oldest', 'Weibull, longest uptime')]
for k, (dist, pol, lab) in enumerate(series):
    d = [x for x in r['e2'] if x['t'] == 5 and x['dist'] == dist and x['policy'] == pol]
    xs = [x['M_on_min'] for x in d]
    a.plot(xs, [x['p_sim'] for x in d], color=C[k], lw=1.0, marker=M[k], ms=4, label=lab)
    if dist == 'exp':
        a.plot(xs, [x['p_ana'] for x in d], color=C[k], lw=1.0, ls='--', label='estimate $q^t$')
a.set_xscale('log'); a.set_xticks([5, 30, 360, 1440]); a.set_xticklabels(['5 min', '30 min', '6 h', '24 h'])
a.set_ylim(0, 1.02); a.set_xlabel('Mean online time of an issuing peer'); a.set_ylabel('Sessions not hit by churn')
a.grid(True, color='#dddddd', lw=0.4); a.legend(loc='lower right', fontsize=6.5, handletextpad=0.3)
a.set_title('(a) Churn ($t=5$)', fontsize=8)
a = ax[1]
for k, (pol, lab) in enumerate([('random', 'random $S$'), ('least', 'least-loaded $S$')]):
    d = [x for x in r['e3'] if x['policy'] == pol and x['rho'] <= 0.8]
    xs = [x['rho'] for x in d]
    a.plot(xs, [x['med'] for x in d], color=C[k], lw=1.2, marker=M[k], ms=4, label=lab + ', median')
    a.plot(xs, [x['p95'] for x in d], color=C[k], lw=1.0, ls='--', marker=M[k], ms=3, mfc='white', label=lab + ', 95th pct.')
a.set_xlabel(r'Offered load $\nu/\nu_{\max}$ ($n=20$, $t=5$)'); a.set_ylabel('Time to obtain a token (s)')
a.set_ylim(bottom=0); a.grid(True, color='#dddddd', lw=0.4); a.legend(loc='upper left', fontsize=6.5, handletextpad=0.3)
a.set_title('(b) Load', fontsize=8)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig('fig-p2psim.pdf')
