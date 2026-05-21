import numpy as np
from elastica._rotations import _inv_rotate
from elastica._linalg import _batch_cross, _batch_matvec, _batch_norm
from elastica.contact_utils import _elements_to_nodes_inplace
from mesh_pyelastica.virtual_muscles import RodVirtualMuscleGroupParallelConnection

def compute_all_muscle_forces(positions, Q, elem_idx_list, 
                               vectors_to_control_points_list,
                               muscles,
                               activation_values,
                               contact_k,cavity_radius):
    n_muscles = len(muscles)
    start_idx = np.zeros(n_muscles, dtype=np.int64)
    end_idx   = np.zeros(n_muscles, dtype=np.int64)

    # match RodVirtualMuscleGroupParallelConnection.__init__
    for i, idx in enumerate(elem_idx_list):
        start_idx[i] = end_idx[i-1].copy()
        end_idx[i]   = start_idx[i] + len(idx)

    elem_idx_flat = np.hstack(elem_idx_list)
    vcp_flat      = np.hstack(vectors_to_control_points_list)

    # replicate _apply_force_numba_1
    control_points, vcp_world, element_positions = \
        RodVirtualMuscleGroupParallelConnection._apply_force_numba_1(
            positions, Q, elem_idx_flat, vcp_flat
        )

    external_forces  = np.zeros_like(positions)         # (3, 31)
    external_torques = np.zeros_like(element_positions) # (3, 30)

    current_muscle_length   = np.zeros(n_muscles)
    current_force_magnitude = np.zeros(n_muscles)
    start_direction = np.zeros((3, n_muscles))
    end_direction   = np.zeros((3, n_muscles))
    nodal_contact_forces   = np.zeros_like(positions) 

    for i in range(n_muscles):
        start = start_idx[i]
        end   = end_idx[i]
        (current_muscle_length[i],
         current_force_magnitude[i],
         _,#start_direction[:, i],
         end_direction[:, i]) = muscles[i].compute_force(
            control_points[:, start:end], activation_values[i]
        )
        element_contact_forces  =  muscles[i].compute_contact_force(control_points[:, start:end],contact_k,cavity_radius)
        _elements_to_nodes_inplace(element_contact_forces,nodal_contact_forces)

    # replicate _apply_force_numba_2
    RodVirtualMuscleGroupParallelConnection._apply_force_numba_2(
        current_force_magnitude,
        start_direction,
        end_direction,
        element_positions,
        Q,
        elem_idx_flat,
        vcp_world,
        n_muscles,
        start_idx,
        end_idx,
        external_forces,
        external_torques,
    )

    return external_forces+nodal_contact_forces, external_torques

def solve_for_stiffness_from_measurements(
        configurations,
        rest_sigma,
        rest_kappa,
        rest_lengths,
        rest_voronoi_lengths,
        ref_shear_matrix,
        ref_bend_matrix,
        ):
    n_elem = rest_lengths.shape[-1]
    n_voronoi = n_elem - 1

    S_numerator   = np.zeros((3, n_elem))
    S_denominator = np.zeros((3, n_elem))
    B_numerator   = np.zeros((3, n_voronoi))
    B_denominator = np.zeros((3, n_voronoi))

    # --- R² accumulators ---
    S_y_sum = np.zeros((3, n_elem))
    S_y2_sum = np.zeros((3, n_elem))
    S_sse    = np.zeros((3, n_elem))

    B_y_sum = np.zeros((3, n_voronoi))
    B_y2_sum = np.zeros((3, n_voronoi))
    B_sse    = np.zeros((3, n_voronoi))

    for positions, Q, f_measured, c_measured in configurations:

        # --- geometry ---
        diff       = positions[:, 1:] - positions[:, :-1]
        lengths    = _batch_norm(diff) + 1e-14
        tangents   = diff / lengths

        dilatation = lengths / rest_lengths
        voronoi_lengths = 0.5 * (lengths[:-1] + lengths[1:])
        voronoi_dilatation = voronoi_lengths / rest_voronoi_lengths
        voronoi_dilatation_inv_cube = 1.0 / voronoi_dilatation**3

        z = np.array([0., 0., 1.]).reshape(3, 1)

        sigma = dilatation * _batch_matvec(Q, tangents) - z
        kappa = _inv_rotate(Q) / rest_voronoi_lengths

        # --- internal force reconstruction ---
        internal_forces_free = -f_measured[:, 1:]
        cosserat_internal_stress = -np.cumsum(
            internal_forces_free[:, ::-1], axis=1
        )[:, ::-1]

        internal_stress = np.einsum(
            'ijk,jk->ik', Q, cosserat_internal_stress
        ) * dilatation

        # --- internal couple ---
        internal_torques = -c_measured

        shear_stretch_couple = (
            _batch_cross(_batch_matvec(Q, tangents), internal_stress)
            * rest_lengths
        )

        bend_torques = internal_torques - shear_stretch_couple

        scaled_couple = -np.cumsum(
            bend_torques[:, -1:0:-1], axis=1
        )[:, ::-1]

        internal_couple = scaled_couple / voronoi_dilatation_inv_cube

        # --- residuals ---
        sigma_diff = sigma - rest_sigma
        kappa_diff = kappa - rest_kappa

        # ===== S fit =====
        S_hat = S_numerator / (S_denominator + 1e-14)
        S_pred = S_hat * sigma_diff

        S_numerator   += internal_stress * sigma_diff
        S_denominator += sigma_diff**2

        # ===== B fit =====
        B_hat = B_numerator / (B_denominator + 1e-14)
        B_pred = B_hat * kappa_diff

        B_numerator   += internal_couple * kappa_diff
        B_denominator += kappa_diff**2

        # ===== R² accumulation =====
        S_sse += (internal_stress - S_pred) ** 2
        S_y_sum += internal_stress
        S_y2_sum += internal_stress ** 2

        B_sse += (internal_couple - B_pred) ** 2
        B_y_sum += internal_couple
        B_y2_sum += internal_couple ** 2

    # --- solve coefficients ---
    S_diag = np.where(S_denominator > 1e-10,
                      S_numerator / np.maximum(S_denominator,1e-12), np.nan)
    B_diag = np.where(B_denominator > 1e-10,
                      B_numerator / np.maximum(B_denominator,1e-12), np.nan)

    # --- R² computation ---
    S_count = len(configurations)
    B_count = len(configurations)

    S_mean = S_y_sum / (S_count + 1e-14)
    B_mean = B_y_sum / (B_count + 1e-14)

    S_sst = S_y2_sum - S_count * S_mean**2
    B_sst = B_y2_sum - B_count * B_mean**2

    S_r2 = np.where(S_sst > 1e-14, 1 - S_sse / np.maximum(S_sst,1e-12), np.nan)
    B_r2 = np.where(B_sst > 1e-14, 1 - B_sse / np.maximum(B_sst,1e-12), np.nan)

    # --- assemble tensors ---
    S_recovered = np.zeros((3, 3, n_elem))
    B_recovered = np.zeros((3, 3, n_voronoi))

    for j in range(3):
        S_recovered[j, j, :] = np.where(
            np.isfinite(S_diag[j]), S_diag[j], ref_shear_matrix[j, j, :]
        )
        B_recovered[j, j, :] = np.where(
            np.isfinite(B_diag[j]), B_diag[j], ref_bend_matrix[j, j, :]
        )

    return B_recovered, S_recovered, B_r2, S_r2


def solve_for_stiffness_from_measurements_regularized(
        configurations,
        rest_sigma,
        rest_kappa,
        rest_lengths,
        rest_voronoi_lengths,
        ref_shear_matrix,
        ref_bend_matrix,
        lambda_tikhonov=1.0,
        lambda_smooth=0.1,
        huber_delta=None,        # if None, auto-set from data
        min_stiffness=1e-6):
    """
    Recover diagonal S (3,3,n_elem) and B (3,3,n_voronoi) from measurements
    using Huber-robust least squares with Tikhonov and smoothness regularization.

    Parameters
    ----------
    configurations    : list of (positions, Q, f_measured, c_measured)
    lambda_tikhonov   : regularization weight toward ref_shear/bend_matrix
    lambda_smooth     : smoothness regularization weight along rod
    huber_delta       : Huber threshold; None = auto (median absolute residual)
    min_stiffness     : floor for recovered stiffness values
    """
    n_elem = rest_lengths.shape[-1]
    n_voronoi = n_elem - 1
    n_configs = len(configurations)

    # --- collect per-element data across all configurations ---
    # S_data[j][k] = list of (sigma_diff, internal_stress) pairs
    # B_data[j][k] = list of (kappa_diff, internal_couple) pairs
    S_data = [[[] for _ in range(n_elem)]    for _ in range(3)]
    B_data = [[[] for _ in range(n_voronoi)] for _ in range(3)]

    for positions, Q, f_measured, c_measured in configurations:

        # --- geometry ---
        diff       = positions[:, 1:] - positions[:, :-1]
        lengths    = _batch_norm(diff) + 1e-14
        tangents   = diff / lengths
        dilatation = lengths / rest_lengths
        voronoi_lengths    = 0.5*(lengths[:-1] + lengths[1:])
        voronoi_dilatation = voronoi_lengths / rest_voronoi_lengths
        voronoi_dilatation_inv_cube = 1.0 / voronoi_dilatation**3
        z     = np.array([0., 0., 1.]).reshape(3, 1)
        sigma = dilatation * _batch_matvec(Q, tangents) - z
        kappa = _inv_rotate(Q) / rest_voronoi_lengths

        # --- recover internal stress ---
        internal_forces_free = -f_measured[:, 1:]
        cosserat_internal_stress = -np.cumsum(
            internal_forces_free[:, ::-1], axis=1
        )[:, ::-1]
        internal_stress = np.einsum(
            'ijk,jk->ik', Q, cosserat_internal_stress
        ) * dilatation                                             # (3, n_elem)

        # --- recover internal couple ---
        shear_stretch_couple = (
            _batch_cross(_batch_matvec(Q, tangents), internal_stress)
            * rest_lengths
        )
        bend_torques  = -c_measured - shear_stretch_couple
        scaled_couple = -np.cumsum(
            bend_torques[:, -1:0:-1], axis=1
        )[:, ::-1]
        internal_couple = scaled_couple / voronoi_dilatation_inv_cube  # (3, n_voronoi)

        sigma_diff = sigma - rest_sigma
        kappa_diff = kappa - rest_kappa

        # --- store data ---
        for j in range(3):
            for k in range(n_elem):
                if abs(sigma_diff[j, k]) > 1e-10:
                    S_data[j][k].append(
                        (sigma_diff[j, k], internal_stress[j, k])
                    )
            for k in range(n_voronoi):
                if abs(kappa_diff[j, k]) > 1e-10:
                    B_data[j][k].append(
                        (kappa_diff[j, k], internal_couple[j, k])
                    )

    # --- auto-set huber_delta from data if not provided ---
    if huber_delta is None:
        all_S_residuals = []
        all_B_residuals = []
        for j in range(3):
            for k in range(n_elem):
                if len(S_data[j][k]) > 0:
                    x = np.array([d[0] for d in S_data[j][k]])
                    y = np.array([d[1] for d in S_data[j][k]])
                    s_init = np.dot(x, y) / (np.dot(x, x) + 1e-14)
                    all_S_residuals.extend(np.abs(y - s_init * x).tolist())
            for k in range(n_voronoi):
                if len(B_data[j][k]) > 0:
                    x = np.array([d[0] for d in B_data[j][k]])
                    y = np.array([d[1] for d in B_data[j][k]])
                    b_init = np.dot(x, y) / (np.dot(x, x) + 1e-14)
                    all_B_residuals.extend(np.abs(y - b_init * x).tolist())
        huber_delta_S = np.median(all_S_residuals) if all_S_residuals else 1.0
        huber_delta_B = np.median(all_B_residuals) if all_B_residuals else 1.0
        # print(f"Auto huber_delta: S={huber_delta_S:.4e} B={huber_delta_B:.4e}")
    else:
        huber_delta_S = huber_delta
        huber_delta_B = huber_delta

    def huber_weights(residuals, delta):
        """Huber loss weights: 1 for |r|<=delta, delta/|r| otherwise."""
        abs_r = np.abs(residuals)
        return np.where(abs_r <= delta, 1.0, delta / (abs_r + 1e-14))

    def irls_solve(data, s_ref, delta, lambda_t):
        """
        Iteratively Reweighted Least Squares (IRLS) for Huber loss
        with Tikhonov regularization.
        Solves: min sum_c w_c*(s*x_c - y_c)^2 + lambda_t*(s - s_ref)^2
        subject to: s >= min_stiffness
        """
        if len(data) == 0:
            return s_ref, np.nan

        x = np.array([d[0] for d in data])
        y = np.array([d[1] for d in data])

        # initialize with unweighted solution
        num = np.dot(x, y) + lambda_t * s_ref
        den = np.dot(x, x) + lambda_t
        s   = max(min_stiffness, num / den) if den > 1e-14 else s_ref

        # IRLS iterations
        for _ in range(10):
            residuals = y - s * x
            w = huber_weights(residuals, delta)

            # weighted solution with Tikhonov
            num = np.dot(w * x, y) + lambda_t * s_ref
            den = np.dot(w * x, x) + lambda_t
            s_new = max(min_stiffness, num / den) if den > 1e-14 else s_ref

            if abs(s_new - s) / (abs(s) + 1e-14) < 1e-6:
                s = s_new
                break
            s = s_new

        # compute R² with final weights
        residuals = y - s * x
        w = huber_weights(residuals, delta)
        ss_res = np.sum(w * residuals**2)
        y_mean = np.average(y, weights=w)
        ss_tot = np.sum(w * (y - y_mean)**2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-14) if ss_tot > 1e-14 else np.nan

        return s, r2

    # --- solve per element ---
    S_diag = np.full((3, n_elem),    np.nan)
    B_diag = np.full((3, n_voronoi), np.nan)
    S_r2   = np.full((3, n_elem),    np.nan)
    B_r2   = np.full((3, n_voronoi), np.nan)

    for j in range(3):
        for k in range(n_elem):
            S_diag[j, k], S_r2[j, k] = irls_solve(
                S_data[j][k],
                ref_shear_matrix[j, j, k],
                huber_delta_S,
                lambda_tikhonov
            )
        for k in range(n_voronoi):
            B_diag[j, k], B_r2[j, k] = irls_solve(
                B_data[j][k],
                ref_bend_matrix[j, j, k],
                huber_delta_B,
                lambda_tikhonov
            )

    # --- smoothness regularization ---
    def smooth_pass(values, ref_values, lambda_s, n_iter=20):
        """
        Iterative Laplacian smoothing with reference fallback
        for NaN elements.
        """
        v = values.copy()
        for _ in range(n_iter):
            v_new = v.copy()
            for k in range(len(v)):
                if not np.isfinite(v[k]):
                    v_new[k] = ref_values[k]
                    continue
                neighbors = []
                if k > 0          and np.isfinite(v[k-1]): neighbors.append(v[k-1])
                if k < len(v) - 1 and np.isfinite(v[k+1]): neighbors.append(v[k+1])
                if neighbors:
                    neighbor_mean = np.mean(neighbors)
                    v_new[k] = (v[k] + lambda_s * neighbor_mean) \
                               / (1.0 + lambda_s * len(neighbors))
            v = v_new
        return v

    if lambda_smooth > 0:
        for j in range(3):
            S_diag[j] = smooth_pass(S_diag[j], ref_shear_matrix[j,j,:], lambda_smooth)
            B_diag[j] = smooth_pass(B_diag[j], ref_bend_matrix[j,j,:],  lambda_smooth)

    # --- assemble full matrices ---
    S_recovered = np.zeros((3, 3, n_elem))
    B_recovered = np.zeros((3, 3, n_voronoi))
    for j in range(3):
        S_recovered[j, j, :] = np.where(
            np.isfinite(S_diag[j]), S_diag[j], ref_shear_matrix[j, j, :]
        )
        B_recovered[j, j, :] = np.where(
            np.isfinite(B_diag[j]), B_diag[j], ref_bend_matrix[j, j, :]
        )

    # # --- report ---
    # print("S recovery quality:")
    # for j in range(3):
    #     valid = np.isfinite(S_r2[j])
    #     if valid.any():
    #         print(f"  S[{j},{j}]: range [{S_recovered[j,j,:].min():.4e}, "
    #               f"{S_recovered[j,j,:].max():.4e}] | "
    #               f"R²=[{np.nanmin(S_r2[j]):.3f}, {np.nanmax(S_r2[j]):.3f}] | "
    #               f"n_valid={valid.sum()}/{n_elem}")
    #     else:
    #         print(f"  S[{j},{j}]: NOT OBSERVABLE — using ref")

    # print("B recovery quality:")
    # for j in range(3):
    #     valid = np.isfinite(B_r2[j])
    #     if valid.any():
    #         print(f"  B[{j},{j}]: range [{B_recovered[j,j,:].min():.4e}, "
    #               f"{B_recovered[j,j,:].max():.4e}] | "
    #               f"R²=[{np.nanmin(B_r2[j]):.3f}, {np.nanmax(B_r2[j]):.3f}] | "
    #               f"n_valid={valid.sum()}/{n_voronoi}")
    #     else:
    #         print(f"  B[{j},{j}]: NOT OBSERVABLE — using ref")

    return B_recovered, S_recovered, B_r2, S_r2