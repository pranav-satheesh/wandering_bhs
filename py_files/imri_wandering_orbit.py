"""One IMRI per heavy-seed model: the wandering BH's track through its host galaxy, snapshot by snapshot.

An IMRI follows `Notebooks/Paper_results/WanderingBHmergers.ipynb`: a merger of mass ratio q < IMRI_MAX_Q
between a BH flagged wandering and its host's nuclear BH, both read at the last snapshot before the merger.
Of those, the example drawn is the one whose wanderer is tracked over the most snapshots while wandering
inside one galaxy.

The snapshots are 0.5-1 Gyr apart while the orbital period at these radii is a few hundred Myr, so the
positions are samples of the orbit, not a path: the top panels draw them as unconnected points.

    python imri_wandering_orbit.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import h5py

sys.path.append(str(Path(__file__).parent))
import plot_style as ps
import bh_2dplot

ps.set_style('paper', font_scale=1.15)

ID_STRIDE = 10 ** 12
IMRI_MAX_Q = 0.01
MAX_HOST_GROWTH_DEX = 0.7   # a bigger jump between snapshots means the BH changed galaxy
SEED_MASS_CODE = 1e-5
DATA_DIR = Path('/orange/lblecha/pranavsatheesh/wandering_bhs/Data')
FIGURE_DIR = Path(__file__).parent.parent / 'figures'
MODELS = {'SM5_LW10_DFD_3_TNG': 'Heavy-lenient',
          'SM5_LW10_LOWSPIN_RICH_DFD_3_TNG': 'Heavy-strict'}
STAR_PTYPE = 4
STELLAR_DYNAMIC_RANGE_DEX = 4.5   # dex below the peak the greyscale background spans
TRACK_CMAP = 'cool'               # cyan to magenta, legible over the greyscale stars
SCALE_BAR_KPC = 10


def load_mergers(sim_file):
    """Distinct mergers from the raw blackhole_mergers_*.txt logs, in time order.

    Columns used: scale factor, ID1, mass1, ID2, mass2 (code units). Duplicate rows (the same
    merger written twice) are dropped. The logs are read rather than blackhole_mergers.hdf5,
    which SM5_LW10_DFD_3_TNG does not have and which is truncated in the LOWSPIN_RICH run.
    """
    logs = [np.loadtxt(path, usecols=range(1, 6), ndmin=2)
            for path in Path(sim_file, 'blackhole_mergers').glob('blackhole_mergers_*.txt')
            if path.stat().st_size > 0]
    scale_factor, id1, mass1, id2, mass2 = np.vstack(logs).T
    _, unique_rows = np.unique(np.column_stack([scale_factor, id1, id2]), axis=0, return_index=True)
    time_order = unique_rows[np.argsort(scale_factor[unique_rows], kind='stable')]
    return dict(scale_factor=scale_factor[time_order],
                id1=id1[time_order].astype(np.int64), mass1=mass1[time_order],
                id2=id2[time_order].astype(np.int64), mass2=mass2[time_order])


def best_imri(sim_name):
    """The IMRI whose wandering BH has the most snapshots on the wandering leg, with its track."""
    with h5py.File(DATA_DIR / f'wandering_bh_{sim_name}.hdf5', 'r') as cat:
        h = float(cat.attrs['HubbleParam'])
        boxsize = float(cat.attrs['BoxSize_ckpc_over_h'])
        sim_file = cat.attrs['sim_path'] + cat.attrs['sim_name']
        snapshots = cat['snapshot/snap'][:].astype(np.int64)
        snap_a = 1 / (1 + cat['snapshot/redshift'][:].astype(np.float64))
        bh = {k: cat[f'bh/{k}'][:] for k in
              ['snap', 'subhalo_row', 'subhalo_index', 'mass_msun', 'is_wandering',
               'is_closest_to_centre', 'r_kpc', 'r_over_stellar_halfrad', 'redshift',
               'pos_ckpc_over_h']}
        sub = {k: cat[f'subhalo/{k}'][:] for k in
               ['pos_ckpc_over_h', 'stellar_mass_msun', 'stellar_halfrad_kpc']}

    bh_ids = np.load(DATA_DIR / f'wandering_bh_ids_{sim_name}.npy')
    key = bh['snap'].astype(np.int64) * ID_STRIDE + bh_ids
    order = np.argsort(key)
    sorted_key = key[order]

    def row_of(snap, bh_id):
        query = np.atleast_1d(snap).astype(np.int64) * ID_STRIDE + np.atleast_1d(bh_id)
        position = np.clip(np.searchsorted(sorted_key, query), 0, len(order) - 1)
        return np.where(sorted_key[position] == query, order[position], -1)

    mergers = load_mergers(sim_file)
    snap_before = np.searchsorted(snap_a, mergers['scale_factor'], side='right') - 1
    q = np.minimum(mergers['mass1'], mergers['mass2']) / np.maximum(mergers['mass1'], mergers['mass2'])
    seed_seed = (mergers['mass1'] < 1.01 * SEED_MASS_CODE) & (mergers['mass2'] < 1.01 * SEED_MASS_CODE)

    row1 = row_of(snapshots[snap_before], mergers['id1'])
    row2 = row_of(snapshots[snap_before], mergers['id2'])
    found = (row1 >= 0) & (row2 >= 0)
    same_host = found & (bh['subhalo_row'][np.maximum(row1, 0)] == bh['subhalo_row'][np.maximum(row2, 0)])
    wandering1, wandering2 = bh['is_wandering'][np.maximum(row1, 0)], bh['is_wandering'][np.maximum(row2, 0)]
    nuclear1 = ~wandering1 & bh['is_closest_to_centre'][np.maximum(row1, 0)]
    nuclear2 = ~wandering2 & bh['is_closest_to_centre'][np.maximum(row2, 0)]

    best = None
    for merger in np.flatnonzero((q < IMRI_MAX_Q) & ~seed_seed & same_host
                                 & ((wandering1 & nuclear2) | (wandering2 & nuclear1))):
        lighter_is_1 = mergers['mass1'][merger] < mergers['mass2'][merger]
        wanderer_id = mergers['id1'][merger] if lighter_is_1 else mergers['id2'][merger]

        track = np.flatnonzero(bh_ids == wanderer_id)
        track = track[np.argsort(bh['snap'][track])]
        track = track[bh['snap'][track] <= snapshots[snap_before[merger]]]   # drop the remnant
        # the wandering leg: the run of wandering snapshots that ends at the merger
        wandering_leg = []
        for row in reversed(track):
            if not bh['is_wandering'][row]:
                break
            wandering_leg.append(row)
        wandering_leg = np.array(wandering_leg[::-1], dtype=int)
        # the BH keeps wandering through its own dwarf's accretion, and the dwarf's centre is a
        # different frame, so the leg is cut where the host's stellar mass jumps: a galaxy grows
        # smoothly between snapshots, a change of host does not
        host_log_mass = np.log10(sub['stellar_mass_msun'][bh['subhalo_row'][wandering_leg]])
        changed_host = np.flatnonzero(np.abs(np.diff(host_log_mass)) > MAX_HOST_GROWTH_DEX)
        if len(changed_host):
            wandering_leg = wandering_leg[changed_host[-1] + 1:]
        if len(wandering_leg) < 2:
            continue
        if best is None or len(wandering_leg) > len(best['leg']):
            best = dict(merger=merger, wanderer_id=wanderer_id, leg=wandering_leg, track=track)

    leg = best['leg']
    host = bh['subhalo_row'][leg]
    separation = bh['pos_ckpc_over_h'][leg] - sub['pos_ckpc_over_h'][host]
    separation -= boxsize * np.round(separation / boxsize)
    scale_factor = 1 / (1 + bh['redshift'][leg].astype(float))
    best.update(
        label=MODELS[sim_name],
        offset_kpc=separation * scale_factor[:, None] / h,      # physical kpc from the potential minimum
        redshift=bh['redshift'][leg].astype(float),
        snap=bh['snap'][leg].astype(int),
        r_kpc=bh['r_kpc'][leg].astype(float),
        r_over_halfrad=bh['r_over_stellar_halfrad'][leg].astype(float),
        halfrad_kpc=sub['stellar_halfrad_kpc'][host].astype(float),
        host_mstar_track=sub['stellar_mass_msun'][host].astype(float),
        host_index=bh['subhalo_index'][leg].astype(int),
        host_centre_ckpc_over_h=sub['pos_ckpc_over_h'][host].astype(float),
        sim_file=sim_file, hubble_param=h, boxsize=boxsize,
        wanderer_mass=float(min(mergers['mass1'][best['merger']], mergers['mass2'][best['merger']]) * 1e10 / h),
        nuclear_mass=float(max(mergers['mass1'][best['merger']], mergers['mass2'][best['merger']]) * 1e10 / h),
        mass_ratio=float(q[best['merger']]),
        merger_redshift=float(1 / mergers['scale_factor'][best['merger']] - 1),
        host_stellar_mass=float(sub['stellar_mass_msun'][host[-1]]),
        seed_redshift=float(bh['redshift'][best['track'][0]]),
    )
    return best


def mass_label(mass_msun):
    """A mass in Msun as a LaTeX 'a x 10^b'."""
    exponent = int(np.floor(np.log10(mass_msun)))
    return rf"{mass_msun / 10 ** exponent:.1f}\times10^{{{exponent}}}"


def orbital_plane(offset_kpc):
    """Offsets projected onto the plane that holds most of the motion (first two SVD axes)."""
    centred = offset_kpc - offset_kpc.mean(axis=0)
    return np.linalg.svd(centred, full_matrices=False)[2][:2]


def stellar_image(system, point, basis, half_width, nbins=420):
    """Projected stellar surface density of the host at one snapshot, in the track's own plane."""
    redshift = system['redshift'][point]
    coordinates = bh_2dplot._load_subhalo_field(
        system['sim_file'], 'Coordinates', STAR_PTYPE, redshift, system['host_index'][point])
    masses = bh_2dplot._load_subhalo_field(
        system['sim_file'], 'Masses', STAR_PTYPE, redshift, system['host_index'][point])
    offset = np.asarray(coordinates, dtype=float) - system['host_centre_ckpc_over_h'][point]
    offset -= system['boxsize'] * np.round(offset / system['boxsize'])
    plane = (offset / (1 + redshift) / system['hubble_param']) @ basis.T   # physical kpc
    edges = np.linspace(-half_width, half_width, nbins + 1)
    density = bh_2dplot._surface_density(plane[:, 0], plane[:, 1], np.ravel(masses),
                                         edges, 'adaptive', 16, 0.8)
    return bh_2dplot._masked_log_image(density, 'adaptive', STELLAR_DYNAMIC_RANGE_DEX)


if __name__ == '__main__':
    systems = {sim_name: best_imri(sim_name) for sim_name in MODELS}
    bases = {sim_name: orbital_plane(system['offset_kpc']) for sim_name, system in systems.items()}
    tracks = {sim_name: system['offset_kpc'] @ bases[sim_name].T for sim_name, system in systems.items()}
    # both panels on one scale, so the two systems can be compared directly
    half_width = 1.15 * max(np.abs(track).max() for track in tracks.values())

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.2), gridspec_kw=dict(height_ratios=[1.6, 1]))
    for column, (sim_name, system) in enumerate(systems.items()):
        track = tracks[sim_name]
        redshift = system['redshift']
        norm = Normalize(redshift.min(), redshift.max())

        # --- the host galaxy's stars at the last snapshot before the merger -------------------
        ax = axes[0, column]
        ax.set_facecolor('black')
        image, image_norm = stellar_image(system, -1, bases[sim_name], half_width)
        ax.imshow(image.T, origin='lower', extent=(-half_width, half_width, -half_width, half_width),
                  cmap='gray', norm=image_norm, interpolation='nearest', zorder=0)

        # the snapshots are 0.5-1 Gyr apart while the orbit takes a few hundred Myr, so the line joins
        # the sampled positions and is not the path the black hole took
        segments = np.stack([track[:-1], track[1:]], axis=1)
        path = LineCollection(segments, cmap=TRACK_CMAP, norm=norm, linewidth=1.3, alpha=0.55,
                              zorder=2)
        path.set_array(0.5 * (redshift[:-1] + redshift[1:]))
        ax.add_collection(path)
        ax.scatter(track[:, 0], track[:, 1], c=redshift, cmap=TRACK_CMAP, norm=norm, s=55,
                   edgecolor='white', linewidth=0.7, zorder=3)
        ax.scatter([0], [0], marker='*', s=320, color='red', edgecolor='white', linewidth=0.6, zorder=4)

        ax.set(xlim=(-half_width, half_width), ylim=(-half_width, half_width), title=system['label'])
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_artist(AnchoredSizeBar(ax.transData, SCALE_BAR_KPC, f'{SCALE_BAR_KPC:g} kpc', 'lower right',
                                      pad=0.6, color='white', frameon=False,
                                      size_vertical=half_width * 0.012,
                                      fontproperties=fm.FontProperties(size=9)))
        ax.text(0.03, 0.97,
                rf"$M_\bullet = {mass_label(system['wanderer_mass'])}\,M_\odot$" "\n"
                rf"$M_{{\rm nuc}} = {mass_label(system['nuclear_mass'])}\,M_\odot$" "\n"
                rf"$q = {mass_label(system['mass_ratio'])}$" "\n"
                rf"host $M_\star = {mass_label(system['host_stellar_mass'])}\,M_\odot$",
                transform=ax.transAxes, ha='left', va='top', color='white', fontsize=8.5,
                linespacing=1.6, zorder=5)
        colorbar = fig.colorbar(path, ax=ax, fraction=0.046, pad=0.02)
        colorbar.set_label('$z$')
        colorbar.ax.invert_yaxis()

        # --- distance from the galaxy centre, snapshot by snapshot ---------------------------
        ax = axes[1, column]
        ax.plot(redshift, system['r_kpc'], color='0.45', linewidth=1.2, zorder=1)
        ax.scatter(redshift, system['r_kpc'], c=redshift, cmap=TRACK_CMAP, norm=norm, s=50,
                   edgecolor='black', linewidth=0.6, zorder=3)
        ax.axvline(system['merger_redshift'], color='0.6', linestyle=':', linewidth=1.2, zorder=0)
        ax.annotate('merger', (system['merger_redshift'], ax.get_ylim()[1]), textcoords='offset points',
                    xytext=(-4, -10), ha='right', fontsize=8, color='0.35')
        ax.annotate('joins this galaxy', (redshift[0], system['r_kpc'][0]), textcoords='offset points',
                    xytext=(10, -2), fontsize=8, color='0.35')
        ax.set(xlabel='$z$', xlim=(redshift.max() + 0.45, -0.05), ylim=(0, None))

    axes[1, 0].set_ylabel('$r$ from the galaxy centre [kpc]')
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / 'imri_wandering_bh_orbit_heavy_seed_models.pdf')

    for system in systems.values():
        print(f"\n{system['label']}: wanderer ID {system['wanderer_id']}, seeded at z={system['seed_redshift']:.1f}, "
              f"merges at z={system['merger_redshift']:.2f}")
        print(f"  M_BH = {system['wanderer_mass']:.3e} into M_nuc = {system['nuclear_mass']:.3e} Msun, "
              f"q = {system['mass_ratio']:.2e}, host M* = {system['host_stellar_mass']:.2e} Msun")
        print(f"  {'snap':>5} {'z':>6} {'r [kpc]':>9} {'r/Rhalf':>9} {'R_half':>8} {'host M*':>10} {'subhalo':>8}")
        for snap, z, r, rr, rh, ms, si in zip(system['snap'], system['redshift'], system['r_kpc'],
                                              system['r_over_halfrad'], system['halfrad_kpc'],
                                              system['host_mstar_track'], system['host_index']):
            print(f"  {snap:>5d} {z:>6.2f} {r:>9.3f} {rr:>9.3f} {rh:>8.3f} {ms:>10.2e} {si:>8d}")
