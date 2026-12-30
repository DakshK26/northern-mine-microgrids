"""Limits on the number of designs per technology and dispatch-order tests on the saved fronts.

Usage: python analysis/design_dispatch.py <run archive> [results folder] --test TEST
Run compare.py and records.py first. Set NUMBA_NUM_THREADS to the number of cores to use.

fleets    every allocation of the installed turbines, then plants, among the designs retained in the first stage
          (17,166,533 evaluations). CS*_counts.csv holds evaluations and feasible allocations, CS*_limits.csv the
          hypervolume under each limit and CS*_alternatives.csv.gz the non-dominated allocations
rank      four-criterion ranking after adding those allocations to the pooled fronts. Run fleets first
dispatch  every pooled system with an SMR under four dispatch orders, and the ranking under each order.
          Only CS1 has SMRs on its pooled front
bound     smallest annual diesel generation of the selected CS1 system with perfect foresight

In CS*_alternatives.csv.gz, `parent` is the zero-based row of the pooled front and `tech_offset` is 0 for wind and 9
for geothermal. The 36 x columns are eight turbine counts, PV area, eight plant counts, SMR capacity, eight turbine
indices, eight plant indices, battery power and duration.
Add --smoke to check the first site without writing results.
"""
import argparse
import json
from functools import lru_cache
from itertools import combinations_with_replacement
import os
from pathlib import Path

import numpy as np
import pandas as pd
from moocore import is_nondominated
from pymoo.indicators.hv import HV

from compare import CODES, DEMAND, ENERGY, NAMES, OBJ, RESULTS
from records import WEIGHTS, closeness
from mine_energy.config import load_site
from mine_energy.models import diesel, dispatch, lithium, nuclear
from mine_energy.optimization.stage2 import HardwareMenu, IdealMix, Stage1Bundle


def menu(directory, sid, k):
    base = IdealMix(load_site(sid), Stage1Bundle.from_dir(directory), stage1_dir=directory,
                    screen_emissions=True, max_diesel_backup_frac=.03, free_storage=True)
    return HardwareMenu(base, directory, types_per_technology=k)


def encode(df, k):
    x = np.zeros((len(df), 4*k+4))
    for tech, count, index, total in [('wind', 0, 2*k+2, 'n_turbines'),
                                      ('geo', k+1, 3*k+2, 'n_geoplants')]:
        for i in range(2):
            n, j = df[f'n_{tech}_{i+1}'], df[f'{tech}_index_{i+1}']
            assert ((n > 0) == j.notna()).all()
            x[:, count+i], x[:, index+i] = n, j.fillna(0)
        np.testing.assert_array_equal(x[:, count:count+k].sum(1), df[total])
    x[:, [k, 2*k+1, -2, -1]] = df[['pv_km2', 'smr_MW', 'batt_MW', 'batt_h']]
    return x


def evaluate(problem, x):
    return problem.evaluate(x, return_values_of=['F', 'G'])


def metric(site):
    z = np.load(site / 'reference.npz')
    lo, hi = z['lo'], z['hi']
    hv = HV(ref_point=np.full(3, 1.1))
    return lambda f: hv((f-lo)/(hi-lo))


@lru_cache(None)
def allocations(n, size, k):
    # A sorted multiset of unit indices identifies each physically distinct fleet once.
    rows = np.array(list(combinations_with_replacement(range(size), n)))
    counts = np.stack([(rows == i).sum(axis=1) for i in range(size)], axis=1)
    ids = np.argsort(counts == 0, axis=1, kind='stable')[:, :k]
    ids = np.pad(ids, ((0, 0), (0, k-ids.shape[1])))
    nums = np.take_along_axis(counts, ids, axis=1)
    nums[:, size:] = 0
    ids[nums == 0] = 0
    assert (nums.sum(1) == n).all()
    return nums, ids, (nums > 0).sum(1)


def check(problem, df):
    x = encode(df, problem.types_per_technology)
    f, g = evaluate(problem, x)
    np.testing.assert_allclose(f, df[OBJ].to_numpy(), atol=1e-6, rtol=1e-6)
    assert g.max() <= 1e-7
    return x


def enumerate_site(site, pool, smoke):
    score = metric(site)
    # Keep non-dominated alternatives separately by number of installed designs.
    # Each record contains F, parent row in the pooled CSV, technology and full X.
    k = 8  # largest observed min(unit count, menu size), verified below
    candidates, counts = [], []
    for (regime, seed), group in pool.groupby(['regime', 'seed']):
        path = site / regime / 'two_stage' / str(seed) / 'stage1'
        p = menu(path, site.name, k)
        if smoke:
            group = group.iloc[:2]
        x = check(p, group)
        for tech, index, size, label in [(0, 2*k+2, len(p.wind), 'wind'), (k+1, 3*k+2, len(p.geo), 'geo')]:
            for n in np.unique(x[:, tech:tech+k].sum(1)).astype(int):
                if n == 0:
                    continue
                assert min(size, n) <= k
                nums, ids, kinds = allocations(n, size, k)
                ix = np.flatnonzero(x[:, tech:tech+k].sum(1) == n)
                for chunk in np.array_split(ix, max(1, int(np.ceil(len(ix)*len(nums)/16000)))):
                    parents = np.repeat(chunk, len(nums))
                    a = x[parents]
                    a[:, tech:tech+k] = np.tile(nums, (len(chunk), 1))
                    a[:, index:index+k] = np.tile(ids, (len(chunk), 1))
                    f, g = evaluate(p, a)
                    assert np.isfinite(f).all() and np.isfinite(g).all()
                    valid = g.max(axis=1) <= 0
                    types = np.tile(kinds, len(chunk))
                    for t in np.unique(kinds):
                        keep = np.flatnonzero(valid & (types == t))
                        counts.append((regime, seed, label, t, (types == t).sum(), len(keep)))
                        if not len(keep):
                            continue
                        keep = keep[is_nondominated(f[keep])]
                        candidates.append(np.column_stack([f[keep], group.index.to_numpy()[parents[keep]],
                                                           np.full(len(keep), tech), np.full(len(keep), t), a[keep]]))
        print(site.name, regime, seed, 'evaluations', sum(c[-2] for c in counts), flush=True)
        if smoke:
            break
    a = np.vstack(candidates)
    base = pool[OBJ].to_numpy()
    summary, fronts = [], []
    for cap in [2, 3, k]:
        rows = a[a[:, 5] <= cap]
        all_f = np.vstack([base, rows[:, :3]])
        mask = is_nondominated(all_f)
        selected = rows[mask[len(base):]]
        level = 'all' if cap == k else str(cap)
        frontier = all_f[mask]
        summary.append(dict(cap=level, hv=score(frontier), new_three=(selected[:, 5] == 3).sum(),
                            new_four_plus=(selected[:, 5] > 3).sum(), **dict(zip(OBJ, frontier.min(0)))))
        fronts.append(pd.DataFrame(selected, columns=OBJ + ['parent', 'tech_offset', 'types'] +
                                   [f'x{i}' for i in range(x.shape[1])]).assign(cap=level))
    totals = pd.DataFrame(counts, columns=['regime','seed','technology','types','tested','feasible'])
    return (pd.DataFrame(summary), pd.concat(fronts),
            totals.groupby(['regime','seed','technology','types'], as_index=False).sum())


def annual_diesel_cost(m, energy, peak):
    if peak == 0:
        assert energy == 0
        return 0.
    d = m.site.demand
    mult = diesel.diesel_pv_capex_multiplier(energy/peak, m.lifetime, m.discount_rate,
                                            diesel.OVERHAUL_INTERVAL_HOURS, diesel.OVERHAUL_CAPEX_FRACTION)
    litres = energy / (d.diesel_kwh_per_litre * d.generator_efficiency)
    return (peak * (diesel.CAPEX_KW * mult * m._crf_val + diesel.FIXED_C)
            + energy * diesel.VARIABLE_COST + litres * d.diesel_price_usd_per_litre)


def replay(m, r, trace, rule):
    """Use the production cyclic battery solver for four net-load trajectories.

    The trace is adjusted to reflect actual generation after each counterfactual.
    Annual attribution uses cyclic storage and the same one-way efficiency for all sources.
    """
    p = m.hourly_profiles
    wind = p.wind_kw_per_turbine * r.n_turbines
    pv = p.pv_kw_per_m2 * (r.pv_km2*1e6)
    geo = p.geo_kw_per_plant * r.n_geoplants
    load = m.load_kw_hr
    avail = nuclear.OPERATIONAL_FRACTION * r.smr_MW * 1000
    floor = m.smr_min_frac * avail
    spare = avail - floor
    batt = r.batt_MW * 1000
    usable = batt * r.batt_h * lithium.BatteryModel.secondary_dod
    eta = lithium.BatteryModel.charge_discharge_efficiency
    direct = np.clip(load-geo-floor-wind-pv, 0, spare)
    # For the two swaps, run the cyclic solver with the minimum reactor output
    # fixed. Supply the increment before VRE or after storage, respectively.
    extra, rating, frac = direct, avail, m.smr_min_frac
    fixed = geo
    if rule == 'reactor_first':
        extra = np.clip(load-geo-floor, 0, spare)
        fixed, rating, frac = geo+extra, floor, 1.
    elif rule == 'battery_first':
        rating, frac = floor, 1.
    elif rule == 'reactor_charging':
        # Full available output gives the same storage trajectory as filling
        # only spare charge capacity. Back off all unused discretionary output.
        frac = 1.
    elif rule != 'reference':
        raise ValueError(rule)
    out = dispatch.simulate_hourly_dispatch(1, 1., 1, rating, wind, pv, fixed, load,
                                            usable, batt, eta, trace, frac)
    if rule == 'battery_first':
        extra = np.minimum(trace[:, 5], spare)
        trace[:, 5] -= extra
        trace[:, 1] += extra
    elif rule == 'reactor_charging':
        unused = np.minimum(trace[:, 6], spare)
        extra = spare-unused
        trace[:, 6] -= unused
        trace[:, 1] -= unused
    elif rule == 'reference':
        np.testing.assert_allclose([*out[6:], out[0]], r[ENERGY].to_numpy(float), atol=.1, rtol=1e-7)
    demand, clean, start, charge, discharge, backup, spill, end = trace.T
    np.testing.assert_allclose(clean, geo+floor+extra+wind+pv, atol=1e-7, rtol=0)
    np.testing.assert_allclose(demand+charge+spill, clean+discharge+backup, atol=1e-7, rtol=0)
    np.testing.assert_allclose(end, start+charge*eta-discharge/eta, atol=1e-7, rtol=0)
    np.testing.assert_allclose(start, np.roll(end, 1), atol=1e-6, rtol=0)
    assert min(end.min(), backup.min(), spill.min()) >= -1e-7 and end.max() <= usable+1e-7
    assert max(charge.max(), discharge.max()) <= batt+1e-7 and (charge*discharge == 0).all()
    assert np.max(extra-direct) <= 1e-7 or rule in ('reactor_charging', 'reactor_first')
    # The SMR subset contains no geothermal and the reactor minimum is always
    # below demand. Give VRE charging priority over any additional SMR charging.
    assert r.n_geoplants == 0 and floor < load.min()
    used_directly = np.minimum(wind+pv, load-floor-(extra if rule == 'reactor_first' else 0))
    utilized = wind+pv-spill
    vre_delivered = used_directly + (utilized-used_directly)*eta**2
    w = np.divide(wind, wind+pv, out=np.zeros_like(wind), where=wind+pv > 0)
    energy, peak = backup.sum(), backup.max()
    delivered = np.array([(w*vre_delivered).sum(), ((1-w)*vre_delivered).sum(), 0.,
                          DEMAND-energy-vre_delivered.sum(), energy])
    if rule == 'reference':
        np.testing.assert_allclose(delivered, r[ENERGY].to_numpy(float), atol=.1, rtol=1e-7)
    acceptance = [m.social_weights[s] for s in ('wind', 'solar', 'geo', 'nuclear', 'diesel')]
    emissions = energy*m.diesel_wtw_g_per_kwh + diesel.MFG_TOTAL_KG*1000*peak/diesel.BASE_GENSET_KW/m.lifetime
    return dict(rule=rule, diesel_gwh=energy/1e6, peak_mw=peak/1e3, diesel_pct=100*energy/DEMAND,
                **dict(zip(NAMES, delivered/DEMAND*100)), social=100*(1-delivered@acceptance/DEMAND),
                diesel_g_yr=emissions,
                spill_gwh=spill.sum()/1e6, vre_used_gwh=utilized.sum()/1e6, discharge_gwh=discharge.sum()/1e6,
                smr_gwh=(floor+extra).sum()/1e6, diesel_usd_yr=annual_diesel_cost(m, energy, peak))


def dispatch_test(site, pool, picks, smoke):
    rows = []
    trace = np.empty((8760, 8))
    selected = picks[picks.site == CODES[site.name]].iloc[0]
    for (regime, seed), group in pool[pool.smr_MW > 0].groupby(['regime','seed']):
        p = menu(site / regime / 'two_stage' / str(seed) / 'stage1', site.name, 2)
        for (_, r), x in zip(group.iterrows(), check(p, group)):
            m = p.model_for(*p.split(x)[:2])
            pick = selected.source == f'{regime}/two_stage/{seed}' and selected.row == r.row
            for rule in ('reference', 'battery_first', 'reactor_first', 'reactor_charging'):
                stats = replay(m, r, trace, rule)
                if rule == 'reference':
                    cost = stats['diesel_usd_yr']
                    emissions = stats['diesel_g_yr']
                    e = p.build_extras_from_X(x)
                    np.testing.assert_allclose([cost, emissions, stats['social']],
                        [e['costs']['capex']['backup_diesel']*m._crf_val+e['costs']['annual_om']['backup_diesel'],
                         e['emissions_g_per_year']['backup_diesel'], r[OBJ[2]]], rtol=1e-6, atol=1e-5)
                    if pick:
                        np.testing.assert_allclose([stats['diesel_gwh'], stats['peak_mw'], stats['spill_gwh']],
                                                   [selected.diesel_gwh, selected.peak_diesel_mw, selected.curtailed_gwh],
                                                   atol=1e-6)
                rows.append(dict(regime=regime, seed=seed, row=r.row, selected=pick, batt_mw=r.batt_MW,
                                 smr_mw=r.smr_MW, **stats, lcoe=r[OBJ[0]]+(stats['diesel_usd_yr']-cost)/DEMAND,
                                 intensity=r[OBJ[1]]+(stats['diesel_g_yr']-emissions)/DEMAND))
            if smoke:
                return pd.DataFrame(rows)
    assert len(rows) == 4*(pool.smr_MW > 0).sum()
    assert sum(r['selected'] for r in rows) == 4*int(selected.smr_MW > 0)
    return pd.DataFrame(rows)


def rerank(site, pool, replayed):
    ref = json.loads((site/'evaluations/two_stage/1/cur_sim/diesel_reference.json').read_text())
    keys = ['regime', 'seed', 'row']
    rows = []
    for rule, df in replayed.groupby('rule'):
        f = pool.set_index(keys).copy()
        changed = df.set_index(keys)
        assert changed.index.is_unique and len(changed) == (f.smr_MW > 0).sum()
        f.loc[changed.index, OBJ+NAMES] = changed[['lcoe', 'intensity', 'social']+NAMES].to_numpy()
        feasible = f[(f.diesel <= 3) & (f[OBJ[0]] <= ref['lcoe']) & (f[OBJ[1]] <= ref['emissions'])]
        front = feasible[is_nondominated(feasible[OBJ])]
        scores = closeness(front, WEIGHTS)
        best = front.iloc[scores.argmax()]
        rows.append(dict(rule=rule, score=scores.max(), feasible=len(feasible), front=len(front), **dict(zip(keys, best.name)),
                         system=best.system, **best[OBJ+NAMES]))
    return pd.DataFrame(rows)


def foresight(site, pool, picks):
    """Diesel lower bound for the selected system, with and without reactor charging."""
    from scipy.optimize import linprog
    from scipy.sparse import diags, eye, hstack

    pick = picks[picks.site == CODES[site.name]].iloc[0]
    regime, _, seed = pick.source.split('/')
    df = pool[(pool.row == pick.row) & (pool.seed == int(seed)) & (pool.regime == regime)]
    assert len(df) == 1
    r = df.iloc[0]
    p = menu(site / pick.source / 'stage1', site.name, 2)
    x = check(p, df)[0]
    m = p.model_for(*p.split(x)[:2])
    h = m.hourly_profiles
    net = (h.wind_kw_per_turbine*r.n_turbines + h.pv_kw_per_m2*r.pv_km2*1e6
           + h.geo_kw_per_plant*r.n_geoplants - m.load_kw_hr)
    avail = nuclear.OPERATIONAL_FRACTION * r.smr_MW * 1000
    power = r.batt_MW*1000
    capacity = r.batt_h*power*lithium.BatteryModel.secondary_dod
    eta = lithium.BatteryModel.charge_discharge_efficiency
    surplus = np.maximum(net+m.smr_min_frac*avail, 0)
    deficit = np.maximum(-net-avail, 0)
    n = len(net)
    # Discharge, charge from ordinary surplus, additional reactor charging, ending inventory.
    # Disjoint hours for discharge and charge. Cyclic inventory includes the Dec-Jan boundary.
    ident = eye(n)
    diff = diags([1., -1., -1.], [0, -1, n-1], shape=(n, n))
    balance = hstack([ident/eta, -eta*ident, -eta*ident, diff])
    rows = []
    for flex in (False, True):
        charge = np.minimum(surplus, power)
        incremental = np.minimum(np.maximum(net+avail, 0), power)-charge if flex else np.zeros(n)
        hi = np.r_[np.minimum(power, deficit), charge, incremental, np.full(n, capacity)]
        constraints = dict(A_eq=balance, b_eq=np.zeros(n), bounds=np.column_stack([np.zeros(4*n), hi]), method='highs')
        obj = np.repeat([-1., 0., 0., 0.], n)
        res = linprog(obj, **constraints)
        if not res.success:
            raise RuntimeError(res.message)
        if flex:
            # At maximum discharge, minimize reactor charging. At any hour it can
            # always be replaced first by otherwise curtailed ordinary surplus.
            res = linprog(np.repeat([0., 0., 1., 0.], n), A_ub=obj[None, :],
                          b_ub=[res.fun+1e-6], **constraints)
            if not res.success:
                raise RuntimeError(res.message)
        dis, ch, extra, soc = res.x.reshape(4, n)
        np.testing.assert_allclose(soc-np.roll(soc, 1), eta*(ch+extra)-dis/eta, atol=1e-6, rtol=0)
        assert (ch+extra <= power+1e-6).all() and (dis*(ch+extra) < 1e-6).all()
        assert (np.minimum(surplus-ch, extra) < 1e-6).all()
        rows.append(dict(reactor_charging=flex, diesel_gwh=(deficit-dis).sum()/1e6,
                         extra_charge_gwh=extra.sum()/1e6, spill_gwh=(surplus-ch).sum()/1e6))
    return pd.DataFrame(rows)


def rank_fleets(site, pool, path):
    """Recompute the four-criterion ranking on the expanded nondominated sets."""
    alt = pd.read_csv(path, dtype={'cap': str})
    xcols = [f'x{i}' for i in range(36)]
    alt['parent'] = alt.parent.astype(int)
    unique = alt.drop_duplicates(['parent']+xcols).copy()
    unique[['regime','seed','row']] = pool.loc[unique.parent, ['regime','seed','row']].to_numpy()
    for (regime, seed), group in unique.groupby(['regime','seed']):
        p = menu(site / regime / 'two_stage' / str(seed) / 'stage1', site.name, 8)
        shares = []
        for x, f in zip(group[xcols].to_numpy(), group[OBJ].to_numpy()):
            e = p.build_extras_from_X(x)
            np.testing.assert_allclose(e['F'], f, rtol=1e-6, atol=1e-6)
            assert max(e['G']) <= 1e-7
            shares.append([100*e['annual_kwh'][t]/DEMAND for t in ('wind','solar','geo','smr','diesel')])
        unique.loc[group.index, NAMES] = np.array(shares)
    alt = alt.merge(unique[['parent']+xcols+NAMES], on=['parent']+xcols, validate='many_to_one')
    rows = []
    for label in ('2','3','all'):
        keep = OBJ+NAMES+['parent','types']
        base = pool.assign(parent=pool.index, types=np.nan)
        candidates = pd.concat([base[keep], alt.loc[alt.cap == label, keep]], ignore_index=True)
        front = candidates[is_nondominated(candidates[OBJ].to_numpy())]
        scores = closeness(front, WEIGHTS)
        best = front.iloc[scores.argmax()]
        rows.append(dict(cap=label, score=scores.max(), **best))
    return pd.DataFrame(rows)


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument('root', type=Path)
    args.add_argument('folder', type=Path, nargs='?', default=RESULTS)
    args.add_argument('--smoke', action='store_true')
    args.add_argument('--test', choices=['fleets', 'rank', 'dispatch', 'bound'], required=True)
    opt = args.parse_args()
    os.environ['MINE_FLUID_POLICY'] = str(opt.root / 'fluid_policy.json')
    output = opt.folder / 'design_dispatch'
    for sid, code in CODES.items():
        site = opt.root / 'benchmark' / sid
        pool = pd.read_csv(opt.folder / f'{code}_two_stage.csv')
        assert not pool.duplicated(['regime','seed','row']).any()
        if opt.test == 'fleets':
            tables = dict(zip(['limits','alternatives','counts'], enumerate_site(site, pool, opt.smoke)))
        elif opt.test == 'dispatch':
            print(code, 'portfolios', len(pool), 'with SMR', (pool.smr_MW > 0).sum())
            if not (pool.smr_MW > 0).any():
                continue
            tables = {'dispatch': dispatch_test(site, pool, pd.read_csv(opt.folder / 'presented.csv'), opt.smoke)}
            if not opt.smoke:
                tables['ranking'] = rerank(site, pool, tables['dispatch'])
        elif opt.test == 'bound':
            if code != 'CS1':
                continue
            tables = {'bound': foresight(site, pool, pd.read_csv(opt.folder / 'presented.csv'))}
        elif opt.test == 'rank':
            tables = {'fleet_ranking': rank_fleets(site, pool, output / f'{code}_alternatives.csv.gz')}
        print(code, next(iter(tables.values())).head().to_string(index=False))
        if opt.smoke:
            break
        output.mkdir(exist_ok=True)
        for name, df in tables.items():
            ext = 'csv.gz' if name == 'alternatives' else 'csv'
            df.to_csv(output / f'{code}_{name}.{ext}', index=False)


if __name__ == '__main__':
    main()
