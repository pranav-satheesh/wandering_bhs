"""Triple and multiple BH systems among the central and nuclear BHs of the heavy-seed runs.

Applies the triplet-formation criterion of Li et al. (2026), "Set them free: extending RAMCOAL
to model massive black hole triplets in hydrodynamical simulations of galaxies"
(arXiv:2607.04121), to the BRAHMA heavy-lenient and heavy-restrictive boxes.

RAMCOAL is a subgrid model inside RAMSES, so its triplet trigger is written in terms of the
sink resolution sphere rather than a merger-tree delay time. The three tests it applies are

  proximity (Sec. 5.1)  all three MBHs lie closer to their common centre of mass than the
                        resolution sphere radius R_sp = 4 dx, carried by a single sink;

  inner pair (Eq. 13)   E_kin < |E_pot|  and  M_enc,gas+star < 2 (M_1 + M_2),
                        the stage-1 -> stage-2 condition that makes the pair a bound binary;

  outer capture (Eq. 16)  M_enc,out <~ 2 (M_pri + M_sec + M_out)  or  |E_K,out| <~ |E_P,out|,
                        which promotes the outer MBH's orbit and turns the hierarchical
                        triplet (state 4) into an active, chaotic one (state 5).

The RAMSES resolution element dx has no exact counterpart in AREPO; the scale below which BH
orbits stop being followed is the BH gravitational softening, so R_sp is set to a multiple of
it (SPHERE_SOFTENING_FACTOR) and the multiple is scanned rather than asserted.

Systems of four or more BHs follow Sec. 5.5: the 3-body prescription handles at most three
MBHs, so excess BHs are removed by merging the most massive pairs first until three remain.

The BH populations are the ones used throughout the paper: a wandering BH sits outside
R_1/2,star, the nuclear BH is the BH inside R_1/2,star closest to the potential minimum, and
the central BHs are the remaining BHs inside R_1/2,star. A triple candidate is therefore a
subhalo whose nuclear BH has at least two central BHs for company.
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import h5py

from cosmo_sim_tools import brahma

SEED_MODELS = {'SM5_LW10_DFD_3_TNG': 'Heavy-lenient',
               'SM5_LW10_LOWSPIN_RICH_DFD_3_TNG': 'Heavy-restrictive'}

SIM_PATH = ('/orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/'
            'L12p5n512/AREPO/')
DATA_DIR = Path('/orange/lblecha/pranavsatheesh/wandering_bhs/Data')

GRAVITY_KPC_KMS2_PER_MSUN = 4.300917270e-6   # G in kpc (km/s)^2 / Msun

# SofteningTypeOfPartType5 = 2, so BHs take SofteningComovingType2 = 4 ckpc/h with
# SofteningMaxPhysType2 = 4 kpc/h, from the runs' parameters-usedvalues
BH_SOFTENING_COMOVING_CKPC_OVER_H = 4.0
BH_SOFTENING_MAX_PHYSICAL_KPC_OVER_H = 4.0
SPHERE_SOFTENING_FACTOR = 1.0                # R_sp in units of the BH softening

GAS_PTYPE, STAR_PTYPE, BH_PTYPE = 0, 4, 5

# Bonetti et al. (2018a) table axes that RAMCOAL draws its chaotic outcome from,
# Li et al. (2026) Eqs. 17-18
BONETTI_LOG_PRIMARY_MASS_BINS = np.arange(5, 11)
BONETTI_MASS_RATIO_BINS = np.array([0.0316, 0.1, 0.3162, 1.0])


def bh_softening_physical_kpc(scale_factor, hubble_param):
    """Plummer-equivalent BH softening in physical kpc, with AREPO's physical cap."""
    return min(BH_SOFTENING_COMOVING_CKPC_OVER_H * scale_factor,
               BH_SOFTENING_MAX_PHYSICAL_KPC_OVER_H) / hubble_param


# ----------------------------------------------------- group-ordered particle access ----

def group_ordered_offsets(sim_file, snap):
    """Per-subhalo lengths and start rows for every particle type, plus the per-file offsets.

    A group-ordered snapshot stores particles group by group, and within a group subhalo by
    subhalo, so a subhalo's particles of one type start at its own group's offset plus the
    particles of the earlier subhalos sharing that group. This is the all-type version of
    bh_particle_start in wandering_bh_catalog.py, in the (6,)/(6, n_files) layout that
    brahma.snapshot.loadSubhalo_groupordered expects.
    """
    subhalo_cat = brahma.groupcat.loadSubhalos_postprocessed(
        sim_file, snap, fields=['SubhaloLenType', 'SubhaloGrNr'])
    group_cat = brahma.groupcat.loadHalos_postprocessed(
        sim_file, snap, fields=['GroupLenType', 'GroupFirstSub'])

    subhalo_len = np.asarray(subhalo_cat['SubhaloLenType'], dtype=np.int64)
    subhalo_grnr = np.asarray(subhalo_cat['SubhaloGrNr'], dtype=np.int64).ravel()
    group_len = np.asarray(group_cat['GroupLenType'], dtype=np.int64)
    first_sub_of_group = np.asarray(group_cat['GroupFirstSub'], dtype=np.int64).ravel()

    group_start = np.column_stack([np.concatenate([[0], np.cumsum(group_len[:, p])[:-1]])
                                   for p in range(6)])
    subhalo_start = np.column_stack([np.concatenate([[0], np.cumsum(subhalo_len[:, p])[:-1]])
                                     for p in range(6)])
    start_within_group = subhalo_start - subhalo_start[first_sub_of_group[subhalo_grnr]]
    subhalo_offset = group_start[subhalo_grnr] + start_within_group

    chunk_files = sorted(
        glob.glob(os.path.join(sim_file, f'snapdir_{snap:03d}', 'snap-groupordered_*.hdf5')),
        key=lambda name: int(name.split('.')[-2]))
    particles_per_chunk = np.array(
        [h5py.File(name, 'r')['Header'].attrs['NumPart_ThisFile'] for name in chunk_files],
        dtype=np.int64).T
    snap_offsets = np.concatenate([np.zeros((6, 1), dtype=np.int64),
                                   np.cumsum(particles_per_chunk, axis=1)], axis=1)

    return subhalo_len, subhalo_offset, snap_offsets


def load_subhalo_particles(sim_file, snap, subhalo_index, p_type, fields, offsets):
    """Particle fields of one subhalo, read straight out of the group-ordered chunks.

    Returns a dict of arrays, empty when the subhalo holds no particles of this type.
    """
    subhalo_len, subhalo_offset, snap_offsets = offsets
    if subhalo_len[subhalo_index, p_type] == 0:
        return {}
    loaded = brahma.snapshot.loadSubhalo_groupordered(
        sim_file, snap, subhalo_index, p_type, fields=fields,
        subset=dict(lenType=subhalo_len[subhalo_index],
                    offsetType=subhalo_offset[subhalo_index],
                    snapOffsets=snap_offsets))
    return {field: np.asarray(loaded[field]) for field in fields if field in loaded}


# ------------------------------------------------------------------- Li et al. tests ----

def is_bound(mass_a, mass_b, separation_kpc, relative_speed_kms):
    """E_kin < |E_pot| for two bodies, Li et al. (2026) Eq. 13 and Eq. 16.

    With the reduced mass on both sides the test is just the escape-speed comparison
    0.5 |dv|^2 < G (m_a + m_b) / r, so it does not depend on which body is which.
    """
    return (0.5 * relative_speed_kms**2
            < GRAVITY_KPC_KMS2_PER_MSUN * (mass_a + mass_b) / separation_kpc)


def baryon_mass_profile(centre_kpc, gas_pos_kpc, gas_mass, star_pos_kpc, star_mass):
    """Radii and cumulative gas+stellar mass about centre_kpc, sorted outwards.

    One sorted profile answers both the M_enc,gas+star of Eq. 13/16 at any radius and the
    influence radius, so the particles are only walked through once per system.
    """
    positions = np.concatenate([gas_pos_kpc, star_pos_kpc])
    masses = np.concatenate([gas_mass, star_mass])
    if not len(masses):
        return np.zeros(0), np.zeros(0)
    radii = np.linalg.norm(positions - centre_kpc, axis=1)
    order = np.argsort(radii)
    return radii[order], np.cumsum(masses[order])


def enclosed_baryon_mass(radius_kpc, profile_radii, profile_cumulative_mass):
    """M_enc,gas+star inside radius_kpc, read off a profile from baryon_mass_profile."""
    n_inside = np.searchsorted(profile_radii, radius_kpc)
    return float(profile_cumulative_mass[n_inside - 1]) if n_inside else 0.0


def influence_radius(target_mass_msun, profile_radii, profile_cumulative_mass):
    """Radius enclosing target_mass_msun in gas and stars, nan when the profile never reaches it.

    Li et al. (2026) Sec. 5.1.1 quote the capture criterion as being met inside r_inf, the
    radius where the enclosed mass falls to the BH-dominated value, so this is the scale at
    which the subgrid triplet model would take over from the resolved dynamics.
    """
    if not len(profile_radii) or profile_cumulative_mass[-1] < target_mass_msun:
        return np.nan
    return float(profile_radii[np.searchsorted(profile_cumulative_mass, target_mass_msun)])


def reduce_to_three(masses, positions_kpc, velocities_kms):
    """Merge the most massive pairs until three BHs remain, Li et al. (2026) Sec. 5.5.

    The 3-body prescription handles at most three MBHs, so a quadruplet or richer system is
    collapsed by merging pairs, most massive first. Merged BHs are replaced by their
    mass-weighted centre of mass and momentum, which conserves both.

    Returns the surviving masses, positions, velocities and the number of forced mergers, the
    count Sec. 5.5 says is logged so it can be treated separately in merger catalogues.
    """
    masses = list(map(float, masses))
    positions_kpc = [np.asarray(p, dtype=float) for p in positions_kpc]
    velocities_kms = [np.asarray(v, dtype=float) for v in velocities_kms]
    forced_mergers = 0

    while len(masses) > 3:
        order = np.argsort(masses)[::-1]
        heaviest, second = int(order[0]), int(order[1])
        combined_mass = masses[heaviest] + masses[second]
        combined_pos = (masses[heaviest] * positions_kpc[heaviest]
                        + masses[second] * positions_kpc[second]) / combined_mass
        combined_vel = (masses[heaviest] * velocities_kms[heaviest]
                        + masses[second] * velocities_kms[second]) / combined_mass
        for index in sorted([heaviest, second], reverse=True):
            del masses[index], positions_kpc[index], velocities_kms[index]
        masses.append(combined_mass)
        positions_kpc.append(combined_pos)
        velocities_kms.append(combined_vel)
        forced_mergers += 1

    return (np.array(masses), np.array(positions_kpc), np.array(velocities_kms), forced_mergers)


def classify_triplet(masses, positions_kpc, velocities_kms, sphere_radius_kpc,
                     gas_pos_kpc, gas_mass, star_pos_kpc, star_mass):
    """Run the Li et al. (2026) proximity, Eq. 13 and Eq. 16 tests on exactly three BHs.

    The inner pair is the most bound pair, i.e. the one with the largest G m_i m_j / r_ij,
    which is the pair RAMCOAL would have hardened first; the remaining BH is the outer one.
    """
    centre_of_mass = np.average(positions_kpc, axis=0, weights=masses)
    radii_from_com = np.linalg.norm(positions_kpc - centre_of_mass, axis=1)

    pairs = [(0, 1), (0, 2), (1, 2)]
    separations = np.array([np.linalg.norm(positions_kpc[i] - positions_kpc[j])
                            for i, j in pairs])
    binding = np.array([masses[i] * masses[j] / separations[k]
                        for k, (i, j) in enumerate(pairs)])
    inner_i, inner_j = pairs[int(np.argmax(binding))]
    outer = ({0, 1, 2} - {inner_i, inner_j}).pop()

    primary, secondary = ((inner_i, inner_j) if masses[inner_i] >= masses[inner_j]
                          else (inner_j, inner_i))
    inner_mass = masses[primary] + masses[secondary]
    inner_separation_kpc = np.linalg.norm(positions_kpc[primary] - positions_kpc[secondary])
    inner_relative_speed = np.linalg.norm(velocities_kms[primary] - velocities_kms[secondary])
    inner_centre = ((masses[primary] * positions_kpc[primary]
                     + masses[secondary] * positions_kpc[secondary]) / inner_mass)
    inner_velocity = ((masses[primary] * velocities_kms[primary]
                       + masses[secondary] * velocities_kms[secondary]) / inner_mass)

    outer_separation_kpc = np.linalg.norm(positions_kpc[outer] - inner_centre)
    outer_relative_speed = np.linalg.norm(velocities_kms[outer] - inner_velocity)

    triple_mass = inner_mass + masses[outer]
    inner_radii, inner_cumulative = baryon_mass_profile(inner_centre, gas_pos_kpc, gas_mass,
                                                        star_pos_kpc, star_mass)
    outer_radii, outer_cumulative = baryon_mass_profile(centre_of_mass, gas_pos_kpc, gas_mass,
                                                        star_pos_kpc, star_mass)
    inner_enclosed_mass = enclosed_baryon_mass(inner_separation_kpc, inner_radii, inner_cumulative)
    outer_enclosed_mass = enclosed_baryon_mass(outer_separation_kpc, outer_radii, outer_cumulative)

    inner_is_bound = is_bound(masses[primary], masses[secondary],
                              inner_separation_kpc, inner_relative_speed)
    inner_mass_dominates = inner_enclosed_mass < 2 * inner_mass
    outer_is_bound = is_bound(masses[outer], inner_mass,
                              outer_separation_kpc, outer_relative_speed)
    outer_mass_dominates = outer_enclosed_mass < 2 * triple_mass

    return dict(
        primary_mass_msun=masses[primary],
        secondary_mass_msun=masses[secondary],
        outer_mass_msun=masses[outer],
        mass_ratio_inner=masses[secondary] / masses[primary],
        mass_ratio_outer=masses[outer] / inner_mass,
        inner_separation_kpc=inner_separation_kpc,
        outer_separation_kpc=outer_separation_kpc,
        max_radius_from_com_kpc=radii_from_com.max(),
        inner_relative_speed_kms=inner_relative_speed,
        outer_relative_speed_kms=outer_relative_speed,
        inner_enclosed_baryon_mass_msun=inner_enclosed_mass,
        outer_enclosed_baryon_mass_msun=outer_enclosed_mass,
        # how far each test is from being met, so a system that fails only because the
        # simulation cannot resolve the separation can be told apart from one that fails
        # because the BHs are simply unrelated members of the same galaxy
        inner_energy_ratio=float(0.5 * inner_relative_speed**2
                                 / (GRAVITY_KPC_KMS2_PER_MSUN * inner_mass / inner_separation_kpc)),
        outer_energy_ratio=float(0.5 * outer_relative_speed**2
                                 / (GRAVITY_KPC_KMS2_PER_MSUN * triple_mass / outer_separation_kpc)),
        inner_enclosed_mass_ratio=float(inner_enclosed_mass / (2 * inner_mass)),
        outer_enclosed_mass_ratio=float(outer_enclosed_mass / (2 * triple_mass)),
        # the radius inside which the baryons no longer outweigh the BHs, i.e. the scale at
        # which the Eq. 16 enclosed-mass test would be met and RAMCOAL would take over
        inner_influence_radius_kpc=influence_radius(2 * inner_mass, inner_radii, inner_cumulative),
        outer_influence_radius_kpc=influence_radius(2 * triple_mass, outer_radii, outer_cumulative),
        # Sec. 5.1: all three closer to the common centre of mass than R_sp
        passes_proximity=bool(radii_from_com.max() < sphere_radius_kpc),
        # Eq. 13: the inner pair is a bound binary the hardening stage can act on
        passes_inner_bound=bool(inner_is_bound),
        passes_inner_enclosed_mass=bool(inner_mass_dominates),
        passes_inner_binary=bool(inner_is_bound and inner_mass_dominates),
        # Eq. 16: either test captures the outer MBH
        passes_outer_bound=bool(outer_is_bound),
        passes_outer_enclosed_mass=bool(outer_mass_dominates),
        passes_outer_capture=bool(outer_is_bound or outer_mass_dominates),
    )


# ------------------------------------------------------------------------ one snapshot ----

def triplets_in_snapshot(sim_file, snap, scale_factor, hubble_param, box_size,
                         candidate_subhalos, sphere_factor):
    """Classify every candidate subhalo of one snapshot, returning one row per candidate."""
    offsets = group_ordered_offsets(sim_file, snap)
    softening_kpc = bh_softening_physical_kpc(scale_factor, hubble_param)
    sphere_radius_kpc = sphere_factor * softening_kpc
    to_kpc = scale_factor / hubble_param
    to_msun = 1e10 / hubble_param

    subhalo_cat = brahma.groupcat.loadSubhalos_postprocessed(
        sim_file, snap, fields=['SubhaloPos', 'SubhaloHalfmassRadType', 'SubhaloMassType'])
    subhalo_pos = np.asarray(subhalo_cat['SubhaloPos'], dtype=float)
    stellar_halfrad = np.asarray(subhalo_cat['SubhaloHalfmassRadType'], dtype=float)[:, STAR_PTYPE]

    rows = []
    for subhalo_index in candidate_subhalos:
        bh = load_subhalo_particles(
            sim_file, snap, subhalo_index, BH_PTYPE,
            ['Coordinates', 'Velocities', 'BH_Mass', 'ParticleIDs', 'BH_Progs'], offsets)
        if not bh:
            continue

        centre = subhalo_pos[subhalo_index]
        # the box wraps around, so a BH near one edge and the centre near the opposite edge
        # are actually close together; the minimum image takes the short way round
        def recentre(coordinates):
            offset = np.asarray(coordinates, dtype=float) - centre
            offset -= box_size * np.round(offset / box_size)
            return offset * to_kpc

        bh_offset_kpc = recentre(bh['Coordinates'])
        bh_radius_kpc = np.linalg.norm(bh_offset_kpc, axis=1)
        bh_mass_msun = np.ravel(bh['BH_Mass']).astype(float) * to_msun
        # Velocities are stored in km/s * sqrt(a), so peculiar velocity is that over sqrt(a)
        bh_velocity_kms = np.asarray(bh['Velocities'], dtype=float) / np.sqrt(scale_factor)
        bh_ids = np.ravel(bh['ParticleIDs']).astype(np.int64)
        bh_progenitors = np.ravel(bh['BH_Progs']).astype(np.int64)

        # the nuclear BH and the central BHs are the ones inside R_1/2,star
        stellar_halfrad_kpc = stellar_halfrad[subhalo_index] * to_kpc
        inside_nucleus = np.flatnonzero(bh_radius_kpc <= stellar_halfrad_kpc)
        if len(inside_nucleus) < 3:
            continue

        # Sec. 5.5 reduces anything richer than a triplet down to three BHs
        masses, positions, velocities, forced_mergers = reduce_to_three(
            bh_mass_msun[inside_nucleus], bh_offset_kpc[inside_nucleus],
            bh_velocity_kms[inside_nucleus])

        gas = load_subhalo_particles(sim_file, snap, subhalo_index, GAS_PTYPE,
                                     ['Coordinates', 'Masses'], offsets)
        star = load_subhalo_particles(sim_file, snap, subhalo_index, STAR_PTYPE,
                                      ['Coordinates', 'Masses'], offsets)
        gas_pos = recentre(gas['Coordinates']) if gas else np.zeros((0, 3))
        gas_mass = np.ravel(gas['Masses']).astype(float) * to_msun if gas else np.zeros(0)
        star_pos = recentre(star['Coordinates']) if star else np.zeros((0, 3))
        star_mass = np.ravel(star['Masses']).astype(float) * to_msun if star else np.zeros(0)

        row = classify_triplet(masses, positions, velocities, sphere_radius_kpc,
                               gas_pos, gas_mass, star_pos, star_mass)
        row.update(
            snap=snap,
            subhalo_index=subhalo_index,
            n_bh_in_nucleus=len(inside_nucleus),
            forced_mergers=forced_mergers,
            stellar_mass_msun=float(subhalo_cat['SubhaloMassType'][subhalo_index, STAR_PTYPE]) * to_msun,
            stellar_halfrad_kpc=stellar_halfrad_kpc,
            bh_softening_kpc=softening_kpc,
            sphere_radius_kpc=sphere_radius_kpc,
            # the BHs that make up the system, so the same triple can be followed
            # between snapshots instead of being counted once per snapshot
            bh_ids=np.sort(bh_ids[inside_nucleus]),
            total_progenitors=int(bh_progenitors[inside_nucleus].sum()),
        )
        rows.append(row)

    return rows


# --------------------------------------------------------------------------------- main ----

def candidate_subhalos_per_snapshot(catalogue_path):
    """Snapshot -> subhalo indices holding at least three BHs inside R_1/2,star.

    Read off the wandering-BH catalogue, which already classifies every BH, so only the
    handful of subhalos that can host a triple are read back out of the snapshots.
    """
    with h5py.File(catalogue_path, 'r') as catalogue:
        subhalo_row = catalogue['bh/subhalo_row'][:]
        is_wandering = catalogue['bh/is_wandering'][:]
        subhalo_snap = catalogue['subhalo/snap'][:]
        subhalo_index = catalogue['subhalo/index'][:]
        n_subhalos = len(subhalo_snap)

    bh_in_nucleus = np.bincount(subhalo_row[~is_wandering], minlength=n_subhalos)
    candidates = np.flatnonzero(bh_in_nucleus >= 3)
    return {int(snap): subhalo_index[candidates[subhalo_snap[candidates] == snap]].tolist()
            for snap in np.unique(subhalo_snap[candidates])}


def write_triplets(out_path, rows, sim_name, sphere_factor):
    """One row per candidate system, with the Li et al. test outcomes alongside."""
    scalar_fields = [key for key, value in rows[0].items()
                     if key != 'bh_ids' and not isinstance(value, np.ndarray)]
    with h5py.File(out_path, 'w') as f:
        f.attrs['sim_name'] = sim_name
        f.attrs['seed_model'] = SEED_MODELS[sim_name]
        f.attrs['sphere_softening_factor'] = sphere_factor
        f.attrs['criterion'] = ('Li et al. 2026 (arXiv:2607.04121): Sec. 5.1 proximity, '
                                'Eq. 13 inner binary, Eq. 16 outer capture, Sec. 5.5 reduction')
        f.attrs['units'] = 'mass: Msun | length: physical kpc | speed: km/s'
        for key in scalar_fields:
            values = np.array([row[key] for row in rows])
            f.create_dataset(key, data=values)
        # the BH membership lists have different lengths per system, so they are stored
        # flattened with a per-system count to split them back up
        id_counts = np.array([len(row['bh_ids']) for row in rows], dtype=np.int32)
        f.create_dataset('bh_ids_count', data=id_counts)
        f.create_dataset('bh_ids_flat', data=np.concatenate([row['bh_ids'] for row in rows]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--simName', default='SM5_LW10_DFD_3_TNG', choices=list(SEED_MODELS))
    parser.add_argument('--simPath', default=SIM_PATH)
    parser.add_argument('--dataDir', default=str(DATA_DIR))
    parser.add_argument('--outDir', default=None, help='default: --dataDir')
    parser.add_argument('--sphereFactor', type=float, default=SPHERE_SOFTENING_FACTOR,
                        help='R_sp in units of the BH gravitational softening')
    parser.add_argument('--snaps', type=int, nargs='*', default=None,
                        help='explicit snapshot numbers, default every snapshot with candidates')
    args = parser.parse_args()

    data_dir = Path(args.dataDir)
    sim_file = os.path.join(args.simPath, args.simName) + '/'
    catalogue_path = data_dir / f'wandering_bh_{args.simName}.hdf5'

    candidates = candidate_subhalos_per_snapshot(catalogue_path)
    if args.snaps:
        candidates = {snap: subhalos for snap, subhalos in candidates.items()
                      if snap in args.snaps}

    with h5py.File(catalogue_path, 'r') as catalogue:
        hubble_param = float(catalogue.attrs['HubbleParam'])
        box_size = float(catalogue.attrs['BoxSize_ckpc_over_h'])
        redshift_of_snap = dict(zip(catalogue['snapshot/snap'][:].astype(int).tolist(),
                                    catalogue['snapshot/redshift'][:].astype(float).tolist()))

    rows = []
    for snap in sorted(candidates):
        redshift = redshift_of_snap[snap]
        snapshot_rows = triplets_in_snapshot(
            sim_file, snap, 1 / (1 + redshift), hubble_param, box_size,
            candidates[snap], args.sphereFactor)
        for row in snapshot_rows:
            row['redshift'] = redshift
        rows.extend(snapshot_rows)
        n_active = sum(row['passes_proximity'] and row['passes_inner_binary']
                       and row['passes_outer_capture'] for row in snapshot_rows)
        print(f'snap {snap} (z={redshift:.2f}): {len(candidates[snap])} candidates, '
              f'{len(snapshot_rows)} with >=3 nuclear BHs, {n_active} active triplets',
              flush=True)

    out_path = Path(args.outDir or args.dataDir) / f'bh_triples_{args.simName}.hdf5'
    write_triplets(out_path, rows, args.simName, args.sphereFactor)
    print(f'wrote {len(rows)} systems to {out_path}')
