def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.004, 0.146, nx_s)
    ys = np.linspace(-0.021, 0.021, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.154, 0.196, nx_h)
    yh = np.linspace(-0.021, 0.096, ny_h)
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

def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)

def score_l_pose(tx, ty, yaw, xy_ds, model_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap = 0.04 * 0.04
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.05]
    if len(pts) < 10:
        return None
    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)
    best_score = 1000000000.0
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    for yaw in np.linspace(-1.31, 1.31, 51):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705)]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            if sc < best_score:
                best_score = sc
                best_tx = tx
                best_ty = ty
                best_yaw = yw
    step_xy = 0.008
    step_yaw = 0.05
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    for round_idx in range(9):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                            continue
                        sc = score_l_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_fine, model_fine)
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw))

def perceive(robot, ctx):
    c_lx = 0.12045454545454545
    c_ly = 0.017045454545454544

    def build_model(nx_s, ny_s, nx_h, ny_h, inset):
        xs = np.linspace(inset, 0.15 - inset, nx_s)
        ys = np.linspace(-0.025 + inset, 0.025 - inset, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.15 + inset, 0.2 - inset, nx_h)
        yh = np.linspace(-0.025 + inset, 0.1 - inset, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def origin_from_center(cx, cy, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (cx - (c * c_lx - s * c_ly), cy - (s * c_lx + c * c_ly))

    def center_from_origin(tx, ty, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (tx + (c * c_lx - s * c_ly), ty + (s * c_lx + c * c_ly))

    def largest_xy_cluster(pts, cell_size):
        min_x = float(np.min(pts[:, 0]))
        min_y = float(np.min(pts[:, 1]))
        ixs = np.floor((pts[:, 0] - min_x) / cell_size).astype(np.int64)
        iys = np.floor((pts[:, 1] - min_y) / cell_size).astype(np.int64)
        grid = {}
        for idx in range(len(pts)):
            key = (int(ixs[idx]), int(iys[idx]))
            if key in grid:
                grid[key].append(idx)
            else:
                grid[key] = [idx]
        visited = set()
        best_indices = []
        for start in grid:
            if start in visited:
                continue
            stack = [start]
            visited.add(start)
            comp_indices = []
            while stack:
                kx, ky = stack.pop()
                comp_indices.extend(grid[kx, ky])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (kx + dx, ky + dy)
                        if nb in grid and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            if len(comp_indices) > len(best_indices):
                best_indices = comp_indices
        if len(best_indices) >= 10:
            return pts[np.array(best_indices, dtype=np.int64)]
        return pts

    def remove_isolated_xy(pts, cell_size, min_neighbors):
        if len(pts) < 40:
            return pts
        min_x = float(np.min(pts[:, 0]))
        min_y = float(np.min(pts[:, 1]))
        ixs = np.floor((pts[:, 0] - min_x) / cell_size).astype(np.int64)
        iys = np.floor((pts[:, 1] - min_y) / cell_size).astype(np.int64)
        counts = {}
        for idx in range(len(pts)):
            key = (int(ixs[idx]), int(iys[idx]))
            counts[key] = counts.get(key, 0) + 1
        keep = np.zeros(len(pts), dtype=bool)
        for idx in range(len(pts)):
            kx = int(ixs[idx])
            ky = int(iys[idx])
            total = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    total += counts.get((kx + dx, ky + dy), 0)
            if total >= min_neighbors:
                keep[idx] = True
        if int(np.sum(keep)) >= 20 and int(np.sum(keep)) >= int(0.6 * len(pts)):
            return pts[keep]
        return pts

    def build_dist_map(xy_all, res, pad, cap_max):
        min_x = float(np.min(xy_all[:, 0]))
        max_x = float(np.max(xy_all[:, 0]))
        min_y = float(np.min(xy_all[:, 1]))
        max_y = float(np.max(xy_all[:, 1]))
        span = max(max_x - min_x, max_y - min_y) + 2.0 * pad
        if span / res > 180.0:
            res = span / 180.0
        gx0 = min_x - pad
        gy0 = min_y - pad
        grid_w = int(math.ceil((max_x + pad - gx0) / res)) + 1
        grid_h = int(math.ceil((max_y + pad - gy0) / res)) + 1
        d_map = np.full((grid_h, grid_w), cap_max, dtype=float)
        ix = np.floor((xy_all[:, 0] - gx0) / res).astype(np.int64)
        iy = np.floor((xy_all[:, 1] - gy0) / res).astype(np.int64)
        valid = (ix >= 0) & (ix < grid_w) & (iy >= 0) & (iy < grid_h)
        d_map[iy[valid], ix[valid]] = 0.0
        diag = res * 1.4142135623730951
        n_iters = int(math.ceil(cap_max / res)) + 1
        for it in range(n_iters):
            prev = d_map.copy()
            d_map[1:, :] = np.minimum(d_map[1:, :], prev[:-1, :] + res)
            d_map[:-1, :] = np.minimum(d_map[:-1, :], prev[1:, :] + res)
            d_map[:, 1:] = np.minimum(d_map[:, 1:], prev[:, :-1] + res)
            d_map[:, :-1] = np.minimum(d_map[:, :-1], prev[:, 1:] + res)
            d_map[1:, 1:] = np.minimum(d_map[1:, 1:], prev[:-1, :-1] + diag)
            d_map[1:, :-1] = np.minimum(d_map[1:, :-1], prev[:-1, 1:] + diag)
            d_map[:-1, 1:] = np.minimum(d_map[:-1, 1:], prev[1:, :-1] + diag)
            d_map[:-1, :-1] = np.minimum(d_map[:-1, :-1], prev[1:, 1:] + diag)
            if not np.any(d_map < prev - 1e-09):
                break
        return (d_map, gx0, gy0, res, grid_w, grid_h)

    def score_pose_map(tx, ty, yaw, xy_ds, model_xy, d_info, cap_val, w_out):
        d_map, gx0, gy0, res, grid_w, grid_h = d_info
        cap_sq = cap_val * cap_val
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        wx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
        wy = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
        ix = np.floor((wx - gx0) / res).astype(np.int64)
        iy = np.floor((wy - gy0) / res).astype(np.int64)
        inside = (ix >= 0) & (ix < grid_w) & (iy >= 0) & (iy < grid_h)
        d_m2p = np.full(len(wx), cap_val, dtype=float)
        d_m2p[inside] = d_map[iy[inside], ix[inside]]
        d_m2p_sq = np.minimum(d_m2p * d_m2p, cap_sq)
        return float(w_out * np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def score_pose_exact(tx, ty, yaw, xy_ds, model_xy, cap_val, w_out):
        cap_sq = cap_val * cap_val
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
        return float(w_out * np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def fit_quality(tx, ty, yaw, xy_pts, model_xy, d_info, thresh):
        d_map, gx0, gy0, res, grid_w, grid_h = d_info
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_pts[:, 0] - tx
        dy = xy_pts[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        in_frac = float(np.mean(dist_to_l_sq(lx, ly) <= thresh * thresh))
        wx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
        wy = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
        ix = np.floor((wx - gx0) / res).astype(np.int64)
        iy = np.floor((wy - gy0) / res).astype(np.int64)
        inside = (ix >= 0) & (ix < grid_w) & (iy >= 0) & (iy < grid_h)
        cov = np.zeros(len(wx), dtype=bool)
        cov[inside] = d_map[iy[inside], ix[inside]] <= thresh
        cov_frac = float(np.mean(cov))
        return (in_frac, cov_frac)

    def refine_map(tx0, ty0, yaw0, xy_ds, model_xy, d_info, cap_val, w_out, schedule, max_tries):
        best_cx, best_cy = center_from_origin(tx0, ty0, yaw0)
        best_yaw = yaw0
        best_tx, best_ty = (tx0, ty0)
        best_sc = score_pose_map(best_tx, best_ty, best_yaw, xy_ds, model_xy, d_info, cap_val, w_out)
        for step_xy, step_yaw in schedule:
            improved = True
            tries = 0
            while improved and tries < max_tries:
                improved = False
                tries += 1
                cur_cx = best_cx
                cur_cy = best_cy
                cur_yaw = best_yaw
                for dx in (-step_xy, 0.0, step_xy):
                    for dy in (-step_xy, 0.0, step_xy):
                        for dyaw in (-step_yaw, 0.0, step_yaw):
                            if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                                continue
                            ncx = cur_cx + dx
                            ncy = cur_cy + dy
                            nyaw = cur_yaw + dyaw
                            ntx, nty = origin_from_center(ncx, ncy, nyaw)
                            sc = score_pose_map(ntx, nty, nyaw, xy_ds, model_xy, d_info, cap_val, w_out)
                            if sc < best_sc:
                                best_sc = sc
                                best_cx = ncx
                                best_cy = ncy
                                best_yaw = nyaw
                                best_tx = ntx
                                best_ty = nty
                                improved = True
        return (best_sc, best_tx, best_ty, norm_angle(best_yaw))

    def refine_exact(tx0, ty0, yaw0, xy_ds, model_xy, cap_val, w_out, schedule, max_tries):
        best_cx, best_cy = center_from_origin(tx0, ty0, yaw0)
        best_yaw = yaw0
        best_tx, best_ty = (tx0, ty0)
        best_sc = score_pose_exact(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_val, w_out)
        moves = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 0.0, 1.0), (1.0, 0.0, -1.0), (-1.0, 0.0, 1.0), (-1.0, 0.0, -1.0), (0.0, 1.0, 1.0), (0.0, 1.0, -1.0), (0.0, -1.0, 1.0), (0.0, -1.0, -1.0)]
        for step_xy, step_yaw in schedule:
            improved = True
            tries = 0
            while improved and tries < max_tries:
                improved = False
                tries += 1
                cur_cx = best_cx
                cur_cy = best_cy
                cur_yaw = best_yaw
                for mx, my, mw in moves:
                    ncx = cur_cx + mx * step_xy
                    ncy = cur_cy + my * step_xy
                    nyaw = cur_yaw + mw * step_yaw
                    ntx, nty = origin_from_center(ncx, ncy, nyaw)
                    sc = score_pose_exact(ntx, nty, nyaw, xy_ds, model_xy, cap_val, w_out)
                    if sc < best_sc:
                        best_sc = sc
                        best_cx = ncx
                        best_cy = ncy
                        best_yaw = nyaw
                        best_tx = ntx
                        best_ty = nty
                        improved = True
        return (best_sc, best_tx, best_ty, norm_angle(best_yaw))

    def search_yaw_set(yaw_list, xy_coarse, xy_fine, model_coarse, model_fine, d_info, use_prior):
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        scored = []
        for yw in yaw_list:
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            raw_cands = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - c_lx, -s * cx_mean + c * cy_mean - c_ly), (x_hi - 0.2, y_lo + 0.025), (x_hi - 0.2, y_hi - 0.1), (x_lo, y_lo + 0.025)]
            kept = []
            for lx0, ly0 in raw_cands:
                is_dup = False
                for px0, py0 in kept:
                    if math.hypot(lx0 - px0, ly0 - py0) < 0.01:
                        is_dup = True
                        break
                if not is_dup:
                    kept.append((lx0, ly0))
            prior_pen = 0.0
            if use_prior and abs(yw) > 1.12:
                prior_pen = 1.5e-05
            for lx0, ly0 in kept:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = score_pose_map(tx, ty, yw, xy_coarse, model_coarse, d_info, 0.04, 1.15) + prior_pen
                scored.append((sc, tx, ty, norm_angle(yw)))
        scored.sort(key=lambda item: item[0])
        top_cands = []
        for cand in scored:
            sc, tx, ty, yw = cand
            distinct = True
            for ksc, ktx, kty, kyw in top_cands:
                if abs(norm_angle(yw - kyw)) <= 0.2 and math.hypot(tx - ktx, ty - kty) <= 0.025:
                    distinct = False
                    break
            if distinct:
                top_cands.append(cand)
                if len(top_cands) >= 6:
                    break
        med_schedule = [(0.01, 0.06), (0.005, 0.03), (0.0025, 0.015)]
        med_results = []
        for sc0, tx0, ty0, yw0 in top_cands:
            res = refine_map(tx0, ty0, yw0, xy_fine, model_fine, d_info, 0.03, 1.15, med_schedule, 3)
            med_results.append(res)
        med_results.sort(key=lambda item: item[0])
        fine_cands = []
        for cand in med_results:
            sc, tx, ty, yw = cand
            distinct = True
            for ksc, ktx, kty, kyw in fine_cands:
                if abs(norm_angle(yw - kyw)) <= 0.15 and math.hypot(tx - ktx, ty - kty) <= 0.02:
                    distinct = False
                    break
            if distinct:
                fine_cands.append(cand)
                if len(fine_cands) >= 2:
                    break
        fine_schedule = [(0.003, 0.016), (0.0015, 0.008), (0.00075, 0.004), (0.00035, 0.002)]
        best_res = None
        for sc0, tx0, ty0, yw0 in fine_cands:
            res = refine_map(tx0, ty0, yw0, xy_fine, model_fine, d_info, 0.018, 1.15, fine_schedule, 3)
            if best_res is None or res[0] < best_res[0]:
                best_res = res
        return best_res

    def fit_tool_robust(pts, seed_yaws):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        if len(pts) > 12000:
            sel = np.linspace(0, len(pts) - 1, 12000).astype(np.int64)
            pts = pts[sel]
        pts = largest_xy_cluster(pts, 0.025)
        if len(pts) < 10:
            return None
        med_z = float(np.median(pts[:, 2]))
        z_kept = pts[np.abs(pts[:, 2] - med_z) < 0.08]
        if len(z_kept) >= 10:
            pts = z_kept
        pts = remove_isolated_xy(pts, 0.015, 3)
        if len(pts) < 10:
            return None
        z_vals = pts[:, 2]
        z_98 = float(np.percentile(z_vals, 98))
        z_02 = float(np.percentile(z_vals, 2))
        if z_98 - z_02 < 0.012:
            z_top = float(np.median(z_vals))
        else:
            upper = z_vals[z_vals >= z_98 - 0.015]
            if len(upper) >= 15:
                hist, edges = np.histogram(upper, bins=6, range=(z_98 - 0.015, z_98 + 0.003))
                peak_idx = int(np.argmax(hist))
                peak_c = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
                near_peak = upper[np.abs(upper - peak_c) <= 0.006]
                if len(near_peak) >= 5:
                    z_top = float(np.median(near_peak))
                else:
                    z_top = float(np.median(upper))
            else:
                z_top = float(np.median(z_vals))
        tool_z = z_top - 0.025
        if tool_z < 0.01 or tool_z > 0.045:
            tool_z = 0.025
        top_pts = pts[pts[:, 2] >= z_top - 0.012]
        if len(top_pts) >= 30 and len(top_pts) >= 0.2 * len(pts):
            use_pts = top_pts
        else:
            use_pts = pts
        xy = use_pts[:, :2]
        xy_coarse = voxel_downsample_2d(xy, 0.008)
        xy_fine = voxel_downsample_2d(xy, 0.004)
        if len(xy_coarse) < 4 or len(xy_fine) < 4:
            return None
        d_info = build_dist_map(xy, 0.003, 0.05, 0.045)
        model_coarse = build_model(16, 5, 5, 13, 0.003)
        model_fine = build_model(25, 8, 8, 20, 0.0015)
        model_exact = build_model(21, 7, 7, 17, 0.002)
        centered = xy_coarse - np.mean(xy_coarse, axis=0)
        cov = np.dot(centered.T, centered) / max(1, len(centered))
        evals, evecs = np.linalg.eigh(cov)
        pca_yaw = math.atan2(float(evecs[1, 1]), float(evecs[0, 1]))
        primary_yaws = [float(y) for y in np.linspace(-1.25, 1.25, 65)]
        for extra in list(seed_yaws) + [pca_yaw, norm_angle(pca_yaw + math.pi)]:
            ey = norm_angle(extra)
            if abs(ey) <= 1.25:
                primary_yaws.append(ey)
        best_res = search_yaw_set(primary_yaws, xy_coarse, xy_fine, model_coarse, model_fine, d_info, True)
        in_frac, cov_frac = fit_quality(best_res[1], best_res[2], best_res[3], xy_fine, model_fine, d_info, 0.008)
        if in_frac < 0.85 or cov_frac < 0.8:
            full_yaws = [float(y) for y in np.linspace(-math.pi, math.pi, 72, endpoint=False)]
            for extra in list(seed_yaws) + [pca_yaw, norm_angle(pca_yaw + math.pi)]:
                full_yaws.append(norm_angle(extra))
            alt_res = search_yaw_set(full_yaws, xy_coarse, xy_fine, model_coarse, model_fine, d_info, False)
            alt_in, alt_cov = fit_quality(alt_res[1], alt_res[2], alt_res[3], xy_fine, model_fine, d_info, 0.008)
            if alt_in + alt_cov > in_frac + cov_frac + 0.05 or alt_res[0] < best_res[0] * 0.85:
                best_res = alt_res
        xy_exact = voxel_downsample_2d(xy, 0.005)
        if len(xy_exact) < 10:
            xy_exact = xy_fine
        exact_schedule = [(0.002, 0.01), (0.0008, 0.004), (0.0003, 0.0015)]
        final_res = refine_exact(best_res[1], best_res[2], best_res[3], xy_exact, model_exact, 0.016, 1.15, exact_schedule, 2)
        return (np.array([final_res[1], final_res[2], tool_z], dtype=float), norm_angle(final_res[3]))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        b_raw = robot.color_points('blue')
        if b_raw is not None:
            bp = np.asarray(b_raw, dtype=float)
            if bp.ndim == 2 and bp.shape[1] >= 3 and (len(bp) > 0):
                bp = bp[np.all(np.isfinite(bp[:, :3]), axis=1), :3]
                if len(bp) > 0:
                    ctx['cube_xyz'] = np.median(bp, axis=0)
                    ctx['cube_yaw'] = 0.0
    seed_yaws = []
    red_res = robot.find_color('red')
    if red_res is not None:
        r_yaw_seed = norm_angle(float(red_res[1]))
        for k in range(4):
            seed_yaws.append(norm_angle(r_yaw_seed + k * 0.5 * math.pi))
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_tool_robust(pts[:, :3], seed_yaws)
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None and red_res is not None:
        r_xyz = np.array(red_res[0], dtype=float)
        r_yaw = norm_angle(float(red_res[1]))
        c = math.cos(r_yaw)
        s = math.sin(r_yaw)
        ox = float(r_xyz[0]) - (c * c_lx - s * c_ly)
        oy = float(r_xyz[1]) - (s * c_lx + c * c_ly)
        tool_xyz = np.array([ox, oy, 0.025], dtype=float)
        tool_yaw = r_yaw
    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw)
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
    hover_levels = [z_grasp + 0.1, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [(0.112, 0.0625), (0.116, 0.0625), (0.12, 0.0625), (0.124, 0.0625), (0.112, 0.058)]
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
    if dist < 1e-06:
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
    gap = max(0.0, 0.15 - lx_c - 0.02)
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