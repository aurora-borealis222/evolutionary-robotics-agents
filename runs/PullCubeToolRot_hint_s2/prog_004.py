def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h, inset=0.002):
    xs = np.linspace(inset, 0.15 - inset, nx_s)
    ys = np.linspace(-0.025 + inset, 0.025 - inset, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.15 + inset, 0.20 - inset, nx_h)
    yh = np.linspace(-0.025 + inset, 0.10 - inset, ny_h)
    hx, hy = np.meshgrid(xh, yh)
    head = np.column_stack((hx.ravel(), hy.ravel()))
    return np.vstack((shaft, head))


def voxel_downsample_2d(xy, cell):
    if len(xy) == 0:
        return xy
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    sx = np.bincount(inv, weights=xy[:, 0]) / cnt
    sy = np.bincount(inv, weights=xy[:, 1]) / cnt
    return np.column_stack((sx, sy))


def remove_isolated_2d(xy, radius, min_neighbors):
    if len(xy) <= min_neighbors + 1:
        return xy
    r2 = radius * radius
    dx = xy[:, 0:1] - xy[:, 0][np.newaxis, :]
    dy = xy[:, 1:2] - xy[:, 1][np.newaxis, :]
    d2 = dx * dx + dy * dy
    nbrs = np.sum(d2 <= r2, axis=1) - 1
    keep = xy[nbrs >= min_neighbors]
    if len(keep) >= 8:
        return keep
    return xy


def largest_cluster_2d(xy, radius):
    n = len(xy)
    if n <= 3:
        return xy
    r2 = radius * radius
    dx = xy[:, 0:1] - xy[:, 0][np.newaxis, :]
    dy = xy[:, 1:2] - xy[:, 1][np.newaxis, :]
    adj = (dx * dx + dy * dy) <= r2
    visited = np.zeros(n, dtype=bool)
    best_comp = []
    for start in range(n):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        comp = [start]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            nbrs = np.where(adj[cur] & (~visited))[0]
            for nb in nbrs:
                visited[nb] = True
                queue.append(int(nb))
                comp.append(int(nb))
        if len(comp) > len(best_comp):
            best_comp = comp
    if len(best_comp) == 0:
        return xy
    return xy[np.asarray(best_comp, dtype=np.int64)]


def filter_largest_cluster_3d(pts, cell, radius):
    if len(pts) < 12:
        return pts
    ds = voxel_downsample_2d(pts[:, :2], cell)
    if len(ds) < 6 or len(ds) > 450:
        return pts
    comp = largest_cluster_2d(ds, radius)
    if len(comp) >= max(4, int(0.35 * len(ds))):
        d2 = np.min(
            (pts[:, 0:1] - comp[:, 0][np.newaxis, :]) ** 2
            + (pts[:, 1:2] - comp[:, 1][np.newaxis, :]) ** 2,
            axis=1,
        )
        kept = pts[d2 <= (radius * 0.9) ** 2]
        if len(kept) >= max(8, int(0.35 * len(pts))):
            return kept
    return pts


def xy_bbox_diag(xy):
    if len(xy) < 2:
        return 0.0
    span_x = float(np.percentile(xy[:, 0], 98) - np.percentile(xy[:, 0], 2))
    span_y = float(np.percentile(xy[:, 1], 98) - np.percentile(xy[:, 1], 2))
    return math.hypot(span_x, span_y)


def find_top_z_plane(z, bin_w=0.003, min_frac=0.08, min_cnt=4):
    if len(z) == 0:
        return 0.05
    z_lo = float(np.percentile(z, 1))
    z_hi = float(np.percentile(z, 99))
    if z_hi - z_lo < 0.006 or len(z) < 20:
        return float(np.median(z[z >= float(np.percentile(z, 70))]))

    n_bins = max(4, int(math.ceil((z_hi - z_lo) / bin_w)))
    hist, edges = np.histogram(z, bins=n_bins, range=(z_lo, z_hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    max_cnt = int(np.max(hist))
    thresh = max(min_cnt, int(math.ceil(min_frac * max_cnt)))
    valid = np.where(hist >= thresh)[0]
    if len(valid) == 0:
        return float(np.percentile(z, 92))

    # Walk down from the highest significant bin to the local peak of the top plane
    idx = int(valid[-1])
    while idx > 0 and hist[idx - 1] >= hist[idx] and centers[idx - 1] >= z_hi - 0.025:
        idx -= 1

    peak_z = float(centers[idx])
    band = z[np.abs(z - peak_z) <= max(0.006, 2.2 * bin_w)]
    if len(band) >= min_cnt:
        return float(np.median(band))
    return peak_z


def extract_tool_points(pts):
    z = pts[:, 2]
    med_z = float(np.median(z))
    pts = pts[np.abs(z - med_z) < 0.09]
    if len(pts) < 10:
        return None, 0.025

    z = pts[:, 2]
    z_top = find_top_z_plane(z, bin_w=0.003, min_frac=0.08, min_cnt=4)
    tool_z = z_top - 0.025

    top_pts = pts[np.abs(z - z_top) <= 0.011]
    body_pts = pts[(z >= tool_z - 0.028) & (z <= tool_z + 0.032)]

    if len(top_pts) >= 35 and xy_bbox_diag(top_pts[:, :2]) >= 0.15:
        return top_pts, tool_z
    if len(body_pts) >= 15:
        return body_pts, tool_z
    return pts, tool_z


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.20), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.20), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.10), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def build_dt_grid(xy, cell=0.004, pad=0.04):
    min_x = float(np.min(xy[:, 0])) - pad
    min_y = float(np.min(xy[:, 1])) - pad
    max_x = float(np.max(xy[:, 0])) + pad
    max_y = float(np.max(xy[:, 1])) + pad
    span = max(max_x - min_x, max_y - min_y, 0.24)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    eff_cell = max(cell, span / 80.0)
    grid_n = int(math.ceil(span / eff_cell)) + 1
    grid_n = max(25, min(grid_n, 81))
    ox = cx - 0.5 * grid_n * eff_cell
    oy = cy - 0.5 * grid_n * eff_cell
    inv_cell = 1.0 / eff_cell

    ix = np.floor((xy[:, 0] - ox) * inv_cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - oy) * inv_cell).astype(np.int64)
    valid = (ix >= 0) & (ix < grid_n) & (iy >= 0) & (iy < grid_n)
    occ = np.zeros((grid_n, grid_n), dtype=bool)
    occ[iy[valid], ix[valid]] = True

    coords = np.arange(grid_n, dtype=float)
    diff2 = (coords[:, np.newaxis] - coords[np.newaxis, :]) ** 2
    big = 1e9
    pass1 = np.where(occ[:, np.newaxis, :], diff2[np.newaxis, :, :], big).min(axis=2)
    dt2 = (pass1[np.newaxis, :, :] + diff2[:, :, np.newaxis]).min(axis=1)
    dt = np.sqrt(np.maximum(dt2, 0.0)) * eff_cell
    return dt, ox, oy, inv_cell, grid_n


def sample_dt_grid(wx, wy, dt_grid, ox, oy, inv_cell, grid_n, cap):
    fx = (wx - ox) * inv_cell - 0.5
    fy = (wy - oy) * inv_cell - 0.5
    max_idx = grid_n - 1.0001
    inside = (fx >= 0.0) & (fx <= max_idx) & (fy >= 0.0) & (fy <= max_idx)
    fxc = np.clip(fx, 0.0, max_idx)
    fyc = np.clip(fy, 0.0, max_idx)
    x0 = fxc.astype(np.int64)
    y0 = fyc.astype(np.int64)
    dx = fxc - x0
    dy = fyc - y0
    v00 = dt_grid[y0, x0]
    v10 = dt_grid[y0, x0 + 1]
    v01 = dt_grid[y0 + 1, x0]
    v11 = dt_grid[y0 + 1, x0 + 1]
    val = (v00 * (1.0 - dx) + v10 * dx) * (1.0 - dy) + (v01 * (1.0 - dx) + v11 * dx) * dy
    return np.where(inside, np.minimum(val, cap), cap)


def huber_from_d(d, delta):
    if delta > 0.0:
        return np.where(d <= delta, d * d, 2.0 * delta * d - delta * delta)
    return d * d


def score_l_pose_dt(tx, ty, yaw, xy_ds, model_xy, dt_grid, ox, oy, inv_cell, grid_n, delta, cap):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out = np.sqrt(np.minimum(dist_to_l_sq(lx, ly), cap * cap) + 1e-12)
    wx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
    wy = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
    d_m2p = sample_dt_grid(wx, wy, dt_grid, ox, oy, inv_cell, grid_n, cap)
    return float(np.mean(huber_from_d(d_out, delta)) + np.mean(huber_from_d(d_m2p, delta)))


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, delta, cap):
    if len(xy_ds) == 0:
        return 1e9
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap_sq = cap * cap
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
    if delta > 0.0:
        d_o = np.sqrt(d_out_sq + 1e-12)
        d_m = np.sqrt(d_m2p_sq + 1e-12)
        return float(np.mean(huber_from_d(d_o, delta)) + np.mean(huber_from_d(d_m, delta)))
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def pose_rmse(tx, ty, yaw, xy_ds, model_xy):
    if len(xy_ds) == 0:
        return 1e9
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = dist_to_l_sq(lx, ly)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.min(diff_x * diff_x + diff_y * diff_y, axis=1)
    return float(math.sqrt(0.5 * (float(np.mean(d_out_sq)) + float(np.mean(d_m2p_sq)))))


def refine_l_pose_dt(tx, ty, yaw, xy_ds, model_xy, dt_grid, ox, oy, inv_cell, grid_n, delta, cap, step_xy, step_yaw, n_rounds, max_tries):
    best_tx = tx
    best_ty = ty
    best_yaw = yaw
    best_sc = score_l_pose_dt(best_tx, best_ty, best_yaw, xy_ds, model_xy, dt_grid, ox, oy, inv_cell, grid_n, delta, cap)
    moves = []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            for dyaw in (-1.0, 0.0, 1.0):
                if dx != 0.0 or dy != 0.0 or dyaw != 0.0:
                    moves.append((dx, dy, dyaw))

    cur_sxy = step_xy
    cur_syaw = step_yaw
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < max_tries:
            improved = False
            tries += 1
            base_tx = best_tx
            base_ty = best_ty
            base_yaw = best_yaw
            for mx, my, ma in moves:
                ntx = base_tx + mx * cur_sxy
                nty = base_ty + my * cur_sxy
                nyaw = base_yaw + ma * cur_syaw
                sc = score_l_pose_dt(ntx, nty, nyaw, xy_ds, model_xy, dt_grid, ox, oy, inv_cell, grid_n, delta, cap)
                if sc < best_sc:
                    best_sc = sc
                    best_tx = ntx
                    best_ty = nty
                    best_yaw = nyaw
                    improved = True
        cur_sxy *= 0.5
        cur_syaw *= 0.5
    return best_sc, best_tx, best_ty, norm_angle(best_yaw)


def refine_l_pose(tx, ty, yaw, xy_ds, model_xy, delta, cap, step_xy, step_yaw, n_rounds, max_tries):
    best_tx = tx
    best_ty = ty
    best_yaw = yaw
    best_sc = score_l_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, delta, cap)
    moves = []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            for dyaw in (-1.0, 0.0, 1.0):
                if dx != 0.0 or dy != 0.0 or dyaw != 0.0:
                    moves.append((dx, dy, dyaw))

    cur_sxy = step_xy
    cur_syaw = step_yaw
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < max_tries:
            improved = False
            tries += 1
            base_tx = best_tx
            base_ty = best_ty
            base_yaw = best_yaw
            for mx, my, ma in moves:
                ntx = base_tx + mx * cur_sxy
                nty = base_ty + my * cur_sxy
                nyaw = base_yaw + ma * cur_syaw
                sc = score_l_pose(ntx, nty, nyaw, xy_ds, model_xy, delta, cap)
                if sc < best_sc:
                    best_sc = sc
                    best_tx = ntx
                    best_ty = nty
                    best_yaw = nyaw
                    improved = True
        cur_sxy *= 0.5
        cur_syaw *= 0.5
    return best_sc, best_tx, best_ty, norm_angle(best_yaw)


def pca_yaw_seeds(xy):
    if len(xy) < 6:
        return []
    centered = xy - np.mean(xy, axis=0)
    cov = np.cov(centered.T)
    if cov.shape != (2, 2):
        return []
    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, int(np.argmax(vals))]
    base = math.atan2(float(major[1]), float(major[0]))
    out = []
    for off in (-0.35, -0.18, 0.0, 0.18, 0.35):
        out.append(norm_angle(base + off))
        out.append(norm_angle(base + math.pi + off))
    return out


def select_diverse_seeds(candidates, max_seeds=12, min_dyaw=0.14, min_dxy=0.020):
    candidates.sort(key=lambda item: item[0])
    seeds = []
    for item in candidates:
        sc, tx, ty, yw = item
        far = True
        for prev in seeds:
            dyaw = abs(norm_angle(yw - prev[3]))
            dxy = math.hypot(tx - prev[1], ty - prev[2])
            if dyaw < min_dyaw and dxy < min_dxy:
                far = False
                break
        if far:
            seeds.append(item)
            if len(seeds) >= max_seeds:
                break
    return seeds


def search_yaw_list(yaw_list, xy_coarse, xy_fine, model_coarse, model_fine, dt_grid, ox, oy, inv_cell, grid_n):
    cx_med = float(np.median(xy_coarse[:, 0]))
    cy_med = float(np.median(xy_coarse[:, 1]))
    cx_avg = float(np.mean(xy_coarse[:, 0]))
    cy_avg = float(np.mean(xy_coarse[:, 1]))
    delta_c = 0.015
    cap_c = 0.050

    candidates = []
    for yw_val in yaw_list:
        yw = norm_angle(float(yw_val))
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_p2 = float(np.percentile(rx, 2))
        x_p98 = float(np.percentile(rx, 98))
        y_p2 = float(np.percentile(ry, 2))
        y_p98 = float(np.percentile(ry, 98))
        x_min = float(np.min(rx))
        x_max = float(np.max(rx))
        y_min = float(np.min(ry))
        y_max = float(np.max(ry))

        rmx = c * model_coarse[:, 0] - s * model_coarse[:, 1]
        rmy = s * model_coarse[:, 0] + c * model_coarse[:, 1]

        loc_candidates = [
            (0.5 * (x_p2 + x_p98) - 0.10, 0.5 * (y_p2 + y_p98) - 0.0375),
            (0.5 * (x_min + x_max) - 0.10, 0.5 * (y_min + y_max) - 0.0375),
            (c * cx_avg + s * cy_avg - 0.1204545, -s * cx_avg + c * cy_avg - 0.0170455),
            (c * cx_med + s * cy_med - 0.1204545, -s * cx_med + c * cy_med - 0.0170455),
            (x_p98 - 0.20, y_p98 - 0.10),
            (x_max - 0.20, y_max - 0.10),
            (x_p2, y_p2 + 0.025),
            (x_min, y_min + 0.025),
            (x_p98 - 0.20, y_p2 + 0.025),
            (x_p2, y_p98 - 0.10),
        ]

        best_for_yaw = None
        for lx0, ly0 in loc_candidates:
            lx = rx - lx0
            ly = ry - ly0
            d_out = np.sqrt(np.minimum(dist_to_l_sq(lx, ly), cap_c * cap_c) + 1e-12)
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            wx = tx + rmx
            wy = ty + rmy
            d_m2p = sample_dt_grid(wx, wy, dt_grid, ox, oy, inv_cell, grid_n, cap_c)
            sc = float(np.mean(huber_from_d(d_out, delta_c)) + np.mean(huber_from_d(d_m2p, delta_c)))
            if best_for_yaw is None or sc < best_for_yaw[0]:
                best_for_yaw = (sc, tx, ty, yw)
        if best_for_yaw is not None:
            candidates.append(best_for_yaw)

    if len(candidates) == 0:
        return None

    seeds = select_diverse_seeds(candidates, max_seeds=12, min_dyaw=0.14, min_dxy=0.020)
    dt_refined = []
    for sc0, tx0, ty0, yw0 in seeds:
        r = refine_l_pose_dt(
            tx0, ty0, yw0, xy_fine, model_fine, dt_grid, ox, oy, inv_cell, grid_n,
            0.010, 0.036, 0.008, 0.045, 5, 4,
        )
        dt_refined.append(r)

    top_refined = select_diverse_seeds(dt_refined, max_seeds=4, min_dyaw=0.08, min_dxy=0.012)
    best_final = None
    for sc1, tx1, ty1, yw1 in top_refined:
        r1 = refine_l_pose(tx1, ty1, yw1, xy_fine, model_fine, 0.007, 0.025, 0.004, 0.022, 4, 3)
        r2 = refine_l_pose(r1[1], r1[2], r1[3], xy_fine, model_fine, 0.004, 0.016, 0.001, 0.008, 4, 3)
        if best_final is None or r2[0] < best_final[0]:
            best_final = r2
    return best_final


def fit_tool_pose(pts, seed_yaw=None):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None

    pts = filter_largest_cluster_3d(pts, cell=0.008, radius=0.032)
    if len(pts) < 10:
        return None

    use_pts, tool_z = extract_tool_points(pts)
    if use_pts is None or len(use_pts) < 10:
        return None

    use_pts = filter_largest_cluster_3d(use_pts, cell=0.008, radius=0.032)
    if len(use_pts) < 10:
        return None

    xy = use_pts[:, :2]
    xy_coarse = remove_isolated_2d(voxel_downsample_2d(xy, 0.009), 0.030, 2)
    xy_fine = remove_isolated_2d(voxel_downsample_2d(xy, 0.005), 0.022, 2)
    if len(xy_coarse) < 6 or len(xy_fine) < 8:
        return None

    dt_grid, ox, oy, inv_cell, grid_n = build_dt_grid(xy_fine, cell=0.004, pad=0.04)
    model_coarse = make_l_model(12, 4, 4, 10, inset=0.003)
    model_fine = make_l_model(21, 7, 7, 18, inset=0.002)

    max_prior = math.radians(75.0)
    pca_seeds = pca_yaw_seeds(xy_coarse)

    primary_yaws = list(np.linspace(-max_prior, max_prior, 61))
    for pyw in pca_seeds:
        if abs(pyw) <= max_prior:
            primary_yaws.append(pyw)
    if seed_yaw is not None:
        sy = norm_angle(seed_yaw)
        if abs(sy) <= max_prior:
            primary_yaws.append(sy)

    best_primary = search_yaw_list(
        primary_yaws, xy_coarse, xy_fine, model_coarse, model_fine,
        dt_grid, ox, oy, inv_cell, grid_n,
    )

    full_yaws = list(np.linspace(-math.pi, math.pi, 145)[:-1]) + pca_seeds
    if seed_yaw is not None:
        full_yaws.append(norm_angle(seed_yaw))
        full_yaws.append(norm_angle(seed_yaw + math.pi))

    best_full = search_yaw_list(
        full_yaws, xy_coarse, xy_fine, model_coarse, model_fine,
        dt_grid, ox, oy, inv_cell, grid_n,
    )

    best_final = best_primary
    if best_final is None:
        best_final = best_full
    elif best_full is not None:
        rmse_p = pose_rmse(best_primary[1], best_primary[2], best_primary[3], xy_fine, model_fine)
        rmse_f = pose_rmse(best_full[1], best_full[2], best_full[3], xy_fine, model_fine)
        if rmse_p > 0.015 or (best_full[0] < 0.85 * best_primary[0] and rmse_f < rmse_p):
            best_final = best_full

    if best_final is None:
        return None
    return np.array([best_final[1], best_final[2], tool_z], dtype=float), norm_angle(best_final[3])


def score_square_2d(cx, cy, yaw, xy_ds, model_sq, half_s, delta, cap):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - cx
    dy = xy_ds[:, 1] - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    ox = np.maximum(np.abs(lx) - half_s, 0.0)
    oy = np.maximum(np.abs(ly) - half_s, 0.0)
    d_out = np.minimum(np.sqrt(ox * ox + oy * oy + 1e-12), cap)
    diff_x = model_sq[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_sq[:, 1:2] - ly[np.newaxis, :]
    d_m2p = np.minimum(np.sqrt(np.min(diff_x * diff_x + diff_y * diff_y, axis=1) + 1e-12), cap)
    return float(np.mean(huber_from_d(d_out, delta)) + np.mean(huber_from_d(d_m2p, delta)))


def fit_square_center_2d(xy_ds, side=0.04, seed_yaw=0.0):
    mean_xy = np.mean(xy_ds, axis=0)
    if len(xy_ds) < 10:
        return mean_xy
    half_s = 0.5 * side
    lin = np.linspace(-half_s + 0.002, half_s - 0.002, 7)
    gx, gy = np.meshgrid(lin, lin)
    model_sq = np.column_stack((gx.ravel(), gy.ravel()))

    yaws = list(np.linspace(0.0, 0.5 * math.pi, 19)[:-1])
    yaws.append(float(seed_yaw))
    best_sc = 1e9
    best_cx = float(mean_xy[0])
    best_cy = float(mean_xy[1])
    best_yw = float(seed_yaw)
    for yw in yaws:
        sc = score_square_2d(best_cx, best_cy, float(yw), xy_ds, model_sq, half_s, 0.005, 0.020)
        if sc < best_sc:
            best_sc = sc
            best_yw = float(yw)

    step_xy = 0.004
    step_yaw = 0.08
    for rnd in range(4):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            bcx = best_cx
            bcy = best_cy
            byw = best_yw
            for mx in (-1.0, 0.0, 1.0):
                for my in (-1.0, 0.0, 1.0):
                    for ma in (-1.0, 0.0, 1.0):
                        if mx == 0.0 and my == 0.0 and ma == 0.0:
                            continue
                        ncx = bcx + mx * step_xy
                        ncy = bcy + my * step_xy
                        nyw = byw + ma * step_yaw
                        sc = score_square_2d(ncx, ncy, nyw, xy_ds, model_sq, half_s, 0.004, 0.015)
                        if sc < best_sc:
                            best_sc = sc
                            best_cx = ncx
                            best_cy = ncy
                            best_yw = nyw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return np.array([best_cx, best_cy], dtype=float)


def estimate_cube_xyz(robot):
    cube_res = robot.find_color('blue')
    cube_xyz = np.array(cube_res[0], dtype=float) if cube_res is not None else None
    cube_yaw = float(cube_res[1]) if cube_res is not None else 0.0

    bpts = robot.color_points('blue')
    if bpts is not None:
        bp = np.asarray(bpts, dtype=float)
        if bp.ndim == 2 and bp.shape[1] >= 3 and len(bp) >= 6:
            fin = np.all(np.isfinite(bp[:, :3]), axis=1)
            bp = bp[fin, :3]
            if len(bp) >= 6:
                med_xy = np.median(bp[:, :2], axis=0)
                med_z = float(np.median(bp[:, 2]))
                bp = bp[(np.linalg.norm(bp[:, :2] - med_xy, axis=1) < 0.08) & (np.abs(bp[:, 2] - med_z) < 0.07)]
                if len(bp) >= 6:
                    bp = filter_largest_cluster_3d(bp, cell=0.005, radius=0.025)
                if len(bp) >= 6:
                    z_top = find_top_z_plane(bp[:, 2], bin_w=0.003, min_frac=0.10, min_cnt=3)
                    top = bp[np.abs(bp[:, 2] - z_top) <= 0.006]
                    if len(top) < 8:
                        top = bp[bp[:, 2] >= z_top - 0.010]
                    if len(top) >= 6:
                        span_x = float(np.percentile(top[:, 0], 98) - np.percentile(top[:, 0], 2))
                        span_y = float(np.percentile(top[:, 1], 98) - np.percentile(top[:, 1], 2))
                        if span_x >= 0.015 and span_y >= 0.015:
                            top_ds = voxel_downsample_2d(top[:, :2], 0.003)
                            c_xy = fit_square_center_2d(top_ds, side=0.04, seed_yaw=cube_yaw)
                            c_z = float(np.median(top[:, 2])) - 0.02
                            cube_xyz = np.array([float(c_xy[0]), float(c_xy[1]), c_z], dtype=float)
                    if cube_xyz is None:
                        z_top_fb = float(np.percentile(bp[:, 2], 95))
                        cube_xyz = np.array([
                            float(np.median(bp[:, 0])),
                            float(np.median(bp[:, 1])),
                            z_top_fb - 0.02,
                        ], dtype=float)
    return cube_xyz, cube_yaw


def perceive(robot, ctx):
    cube_xyz, cube_yaw = estimate_cube_xyz(robot)
    if cube_xyz is not None:
        ctx['cube_xyz'] = np.asarray(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)

    red_res = robot.find_color('red')
    seed_yaw = norm_angle(float(red_res[1])) if red_res is not None else None

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3], seed_yaw=seed_yaw)
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None and red_res is not None:
        r_xyz = np.array(red_res[0], dtype=float)
        r_yaw = norm_angle(float(red_res[1]))
        c = math.cos(r_yaw)
        s = math.sin(r_yaw)
        ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
        oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
        tool_xyz = np.array([ox, oy, 0.025], dtype=float)
        tool_yaw = r_yaw

    if tool_xyz is not None:
        ctx['tool_xyz'] = np.asarray(tool_xyz, dtype=float)
        ctx['tool_yaw'] = float(tool_yaw)
    else:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    grip_offset = 0.0
    grip_yaw = tool_yaw
    if not robot.move([gx, gy, z_hover], grip_yaw):
        grip_offset = math.pi
        grip_yaw = norm_angle(tool_yaw + math.pi)
        robot.move([gx, gy, z_hover], grip_yaw)

    if not robot.move([gx, gy, z_grasp], grip_yaw):
        robot.move([gx, gy, z_grasp + 0.005], grip_yaw)
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)

    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = gx_local


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + 0.008
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [
        (0.112, 0.0625),
        (0.116, 0.0625),
        (0.120, 0.0625),
        (0.124, 0.0625),
        (0.112, 0.058),
    ]

    for lx_c, ly_c in pocket_candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in delta_candidates:
            phi = norm_angle(phi_radial + delta)
            yaw_cmd = norm_angle(phi + grip_offset)
            c = math.cos(phi)
            s = math.sin(phi)
            tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
            tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
            for z_hover in hover_levels:
                if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['hook_phi'] = phi
                        ctx['hook_yaw_cmd'] = yaw_cmd
                        ctx['hook_z'] = z_hook
                        ctx['hook_lx_c'] = lx_c
                        return True
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.112))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        u_pull = np.array([-c, -s], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.55)

    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            break

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)