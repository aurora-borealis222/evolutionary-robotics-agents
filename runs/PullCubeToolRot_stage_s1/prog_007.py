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

    def build_dist_grid(xy, res, pad, cap_dist):
        xmin = float(np.min(xy[:, 0])) - pad
        xmax = float(np.max(xy[:, 0])) + pad
        ymin = float(np.min(xy[:, 1])) - pad
        ymax = float(np.max(xy[:, 1])) + pad
        span_x = max(0.05, xmax - xmin)
        span_y = max(0.05, ymax - ymin)
        eff_res = max(res, span_x / 240.0, span_y / 240.0)
        w = int(math.ceil(span_x / eff_res)) + 1
        h = int(math.ceil(span_y / eff_res)) + 1
        cap_px = cap_dist / eff_res
        max_r = max(1, int(math.ceil(cap_px)))
        big_val = cap_px * cap_px + 10.0
        occ = np.full((h, w), big_val, dtype=float)
        ix = np.clip(np.round((xy[:, 0] - xmin) / eff_res).astype(np.int64), 0, w - 1)
        iy = np.clip(np.round((xy[:, 1] - ymin) / eff_res).astype(np.int64), 0, h - 1)
        occ[iy, ix] = 0.0
        row_d2 = occ.copy()
        for k in range(1, min(max_r + 1, w)):
            k2 = float(k * k)
            row_d2[:, k:] = np.minimum(row_d2[:, k:], occ[:, :-k] + k2)
            row_d2[:, :-k] = np.minimum(row_d2[:, :-k], occ[:, k:] + k2)
        dist2 = row_d2.copy()
        for k in range(1, min(max_r + 1, h)):
            k2 = float(k * k)
            dist2[k:, :] = np.minimum(dist2[k:, :], row_d2[:-k, :] + k2)
            dist2[:-k, :] = np.minimum(dist2[:-k, :], row_d2[k:, :] + k2)
        dist_grid = np.minimum(np.sqrt(dist2) * eff_res, cap_dist)
        return (dist_grid, xmin, ymin, eff_res, w, h)

    def score_grid(tx, ty, yaw, xy_ds, model_xy, grid_info, cap_dist):
        dist_grid, xmin, ymin, eff_res, w, h = grid_info
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out = np.minimum(np.sqrt(dist_to_l_sq(lx, ly)), cap_dist)
        mx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
        my = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
        ix = np.clip(np.round((mx - xmin) / eff_res).astype(np.int64), 0, w - 1)
        iy = np.clip(np.round((my - ymin) / eff_res).astype(np.int64), 0, h - 1)
        d_m2p = dist_grid[iy, ix]
        return float(np.mean(d_out) + np.mean(d_m2p))

    def score_exact(tx, ty, yaw, xy_ds, model_xy, cap_dist):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out = np.minimum(np.sqrt(dist_to_l_sq(lx, ly)), cap_dist)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p = np.minimum(np.sqrt(np.min(diff_x * diff_x + diff_y * diff_y, axis=1)), cap_dist)
        return float(np.mean(d_out) + np.mean(d_m2p))

    def filter_xy_clusters(pts, cell_size):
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
            comp = []
            while stack:
                kx, ky = stack.pop()
                comp.extend(grid[kx, ky])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (kx + dx, ky + dy)
                        if nb in grid and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            if len(comp) > len(best_indices):
                best_indices = comp
        if len(best_indices) < 10:
            return pts
        core = pts[np.array(best_indices, dtype=np.int64)]
        c_xmin = float(np.min(core[:, 0]))
        c_xmax = float(np.max(core[:, 0]))
        c_ymin = float(np.min(core[:, 1]))
        c_ymax = float(np.max(core[:, 1]))
        diag = math.hypot(c_xmax - c_xmin, c_ymax - c_ymin)
        if diag >= 0.18:
            return core
        dx_box = np.maximum(np.maximum(c_xmin - pts[:, 0], pts[:, 0] - c_xmax), 0.0)
        dy_box = np.maximum(np.maximum(c_ymin - pts[:, 1], pts[:, 1] - c_ymax), 0.0)
        d_box = np.hypot(dx_box, dy_box)
        merged = pts[d_box <= 0.12]
        if len(merged) >= len(core):
            return merged
        return core

    def refine_grid(tx0, ty0, yaw0, xy_ds, model_xy, grid_info, cap_dist, schedule, max_tries):
        best_cx, best_cy = center_from_origin(tx0, ty0, yaw0)
        best_yaw = yaw0
        best_tx, best_ty = (tx0, ty0)
        best_sc = score_grid(best_tx, best_ty, best_yaw, xy_ds, model_xy, grid_info, cap_dist)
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
                            sc = score_grid(ntx, nty, nyaw, xy_ds, model_xy, grid_info, cap_dist)
                            if sc < best_sc:
                                best_sc = sc
                                best_cx = ncx
                                best_cy = ncy
                                best_yaw = nyaw
                                best_tx = ntx
                                best_ty = nty
                                improved = True
        return (best_sc, best_tx, best_ty, norm_angle(best_yaw))

    def refine_exact(tx0, ty0, yaw0, xy_ds, model_xy, cap_dist, schedule, max_tries):
        best_cx, best_cy = center_from_origin(tx0, ty0, yaw0)
        best_yaw = yaw0
        best_tx, best_ty = (tx0, ty0)
        best_sc = score_exact(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_dist)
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
                            sc = score_exact(ntx, nty, nyaw, xy_ds, model_xy, cap_dist)
                            if sc < best_sc:
                                best_sc = sc
                                best_cx = ncx
                                best_cy = ncy
                                best_yaw = nyaw
                                best_tx = ntx
                                best_ty = nty
                                improved = True
        return (best_sc, best_tx, best_ty, norm_angle(best_yaw))

    def estimate_tool_z(pts):
        z_vals = pts[:, 2]
        z_02 = float(np.percentile(z_vals, 2))
        z_98 = float(np.percentile(z_vals, 98))
        if z_98 - z_02 < 0.015:
            z_top = float(np.median(z_vals))
        else:
            span = max(0.015, z_98 - z_02)
            nbins = max(6, min(30, int(round(span / 0.004))))
            hist, edges = np.histogram(z_vals, bins=nbins, range=(z_02, z_98 + 0.002))
            min_cnt = max(5, int(0.05 * len(z_vals)))
            z_top = None
            for idx in range(nbins - 1, -1, -1):
                if int(hist[idx]) >= min_cnt:
                    peak_c = 0.5 * (float(edges[idx]) + float(edges[idx + 1]))
                    near_peak = z_vals[np.abs(z_vals - peak_c) <= 0.006]
                    if len(near_peak) >= 5:
                        z_top = float(np.median(near_peak))
                    else:
                        z_top = peak_c
                    break
            if z_top is None:
                upper = z_vals[z_vals >= z_98 - 0.015]
                z_top = float(np.median(upper)) if len(upper) > 0 else float(np.median(z_vals))
        tool_z = z_top - 0.025
        if tool_z < 0.005 or tool_z > 0.08:
            tool_z = 0.025
        return (z_top, tool_z)

    def fit_tool_robust(pts, seed_yaws):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        if len(pts) > 6000:
            sel = np.linspace(0, len(pts) - 1, 6000).astype(np.int64)
            pts = pts[sel]
        pts = filter_xy_clusters(pts, 0.03)
        if len(pts) < 10:
            return None
        med_z = float(np.median(pts[:, 2]))
        z_kept = pts[np.abs(pts[:, 2] - med_z) < 0.08]
        if len(z_kept) >= 10:
            pts = z_kept
        z_top, tool_z = estimate_tool_z(pts)
        top_pts = pts[pts[:, 2] >= z_top - 0.015]
        if len(top_pts) >= 30 and len(top_pts) >= 0.2 * len(pts):
            use_pts = top_pts
        else:
            use_pts = pts
        xy = use_pts[:, :2]
        xy_coarse = voxel_downsample_2d(xy, 0.008)
        xy_fine = voxel_downsample_2d(xy, 0.004)
        xy_polish = voxel_downsample_2d(xy, 0.006)
        if len(xy_coarse) < 4 or len(xy_fine) < 4 or len(xy_polish) < 4:
            return None
        pca_yaws = []
        centered = xy_coarse - np.mean(xy_coarse, axis=0)
        cov = np.dot(centered.T, centered) / max(1, len(centered))
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, int(np.argmax(evals))]
        ang_maj = math.atan2(float(major[1]), float(major[0]))
        for k in range(4):
            pca_yaws.append(norm_angle(ang_maj + k * 0.5 * math.pi))
        yaw_list = [float(y) for y in np.linspace(-1.31, 1.31, 53)]
        for y in np.linspace(-math.pi, math.pi, 72, endpoint=False):
            if abs(float(y)) > 1.31:
                yaw_list.append(float(y))
        for sy in seed_yaws:
            yaw_list.append(norm_angle(sy))
        for py in pca_yaws:
            yaw_list.append(norm_angle(py))
        model_coarse = build_model(12, 4, 4, 10, 0.004)
        model_fine = build_model(20, 7, 7, 16, 0.002)
        model_polish = build_model(16, 5, 5, 13, 0.002)
        cap_coarse = 0.04
        cap_med = 0.03
        cap_fine = 0.02
        grid_coarse = build_dist_grid(xy_coarse, 0.003, 0.045, cap_coarse)
        grid_fine = build_dist_grid(xy_fine, 0.002, 0.04, cap_med)
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        scored_in = []
        scored_out = []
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
            yw_norm = norm_angle(yw)
            for lx0, ly0 in kept:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = score_grid(tx, ty, yw_norm, xy_coarse, model_coarse, grid_coarse, cap_coarse)
                if abs(yw_norm) <= 1.25:
                    scored_in.append((sc, tx, ty, yw_norm))
                else:
                    scored_out.append((sc, tx, ty, yw_norm))

        def pick_distinct(cand_list, max_keep):
            cand_list.sort(key=lambda item: item[0])
            chosen = []
            for cand in cand_list:
                sc, tx, ty, yw = cand
                distinct = True
                for ksc, ktx, kty, kyw in chosen:
                    if abs(norm_angle(yw - kyw)) <= 0.22 and math.hypot(tx - ktx, ty - kty) <= 0.022:
                        distinct = False
                        break
                if distinct:
                    chosen.append(cand)
                    if len(chosen) >= max_keep:
                        break
            return chosen
        top_in = pick_distinct(scored_in, 4)
        top_out = pick_distinct(scored_out, 2)
        med_schedule = [(0.008, 0.05), (0.004, 0.025), (0.002, 0.012), (0.001, 0.006)]
        best_in = None
        for sc0, tx0, ty0, yw0 in top_in:
            res = refine_grid(tx0, ty0, yw0, xy_fine, model_fine, grid_fine, cap_med, med_schedule, 4)
            if best_in is None or res[0] < best_in[0]:
                best_in = res
        best_out = None
        for sc0, tx0, ty0, yw0 in top_out:
            res = refine_grid(tx0, ty0, yw0, xy_fine, model_fine, grid_fine, cap_med, med_schedule, 4)
            if best_out is None or res[0] < best_out[0]:
                best_out = res
        if best_in is None:
            chosen_res = best_out
        elif best_out is None:
            chosen_res = best_in
        elif best_out[0] < 0.5 * best_in[0] and best_in[0] - best_out[0] > 0.002:
            chosen_res = best_out
        else:
            chosen_res = best_in
        if chosen_res is None:
            return None
        polish_schedule = [(0.003, 0.015), (0.0015, 0.0075), (0.0007, 0.0035), (0.0003, 0.0015)]
        final_res = refine_exact(chosen_res[1], chosen_res[2], chosen_res[3], xy_polish, model_polish, cap_fine, polish_schedule, 3)
        return (np.array([final_res[1], final_res[2], tool_z], dtype=float), norm_angle(final_res[3]))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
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
    ctx['tool_yaw'] = float(tool_yaw) if tool_yaw is not None else 0.0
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