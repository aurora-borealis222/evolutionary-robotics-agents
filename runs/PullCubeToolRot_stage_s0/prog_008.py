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

    def largest_cluster_xy(pts, cell=0.03):
        if len(pts) < 15:
            return pts
        xy = pts[:, :2]
        min_xy = np.min(xy, axis=0)
        ix = np.floor((xy[:, 0] - min_xy[0]) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_xy[1]) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq_keys, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        if len(uniq_keys) <= 1:
            return pts
        key_to_idx = {}
        for idx in range(len(uniq_keys)):
            key_to_idx[int(uniq_keys[idx])] = idx
        visited = np.zeros(len(uniq_keys), dtype=bool)
        best_count = -1
        best_members = None
        for start in range(len(uniq_keys)):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            members = []
            total = 0
            while stack:
                cur = stack.pop()
                members.append(cur)
                total += int(cnt[cur])
                ck = int(uniq_keys[cur])
                cx = ck // stride
                cy = ck % stride
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        if ox == 0 and oy == 0:
                            continue
                        nk = (cx + ox) * stride + (cy + oy)
                        nidx = key_to_idx.get(nk)
                        if nidx is not None and (not visited[nidx]):
                            visited[nidx] = True
                            stack.append(nidx)
            if total > best_count:
                best_count = total
                best_members = members
        if best_members is None or best_count < 10:
            return pts
        keep_cell = np.zeros(len(uniq_keys), dtype=bool)
        for m in best_members:
            keep_cell[m] = True
        return pts[keep_cell[inv]]

    def estimate_z_top(z_vals):
        if len(z_vals) < 10:
            return float(np.percentile(z_vals, 90))
        z_hi = float(np.percentile(z_vals, 99))
        upper = z_vals[z_vals >= z_hi - 0.025]
        if len(upper) < 10:
            upper = z_vals
        u_lo = float(np.min(upper))
        u_hi = float(np.max(upper))
        if u_hi - u_lo < 0.002:
            return float(np.median(upper))
        n_bins = max(4, min(40, int(math.ceil((u_hi - u_lo) / 0.002))))
        hist, edges = np.histogram(upper, bins=n_bins, range=(u_lo, u_hi))
        peak_idx = int(np.argmax(hist))
        z_peak = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
        in_top = z_vals[np.abs(z_vals - z_peak) <= 0.009]
        if len(in_top) >= 8:
            return float(np.median(in_top))
        return z_peak

    def build_edt(xy_pts, cell, margin):
        min_xy = np.min(xy_pts, axis=0) - margin
        max_xy = np.max(xy_pts, axis=0) + margin
        span = max_xy - min_xy
        max_dim = max(float(span[0]), float(span[1]))
        if max_dim / cell + 1.0 > 96.0:
            cell = max_dim / 95.0
        w = max(3, int(math.ceil(float(span[0]) / cell)) + 1)
        h = max(3, int(math.ceil(float(span[1]) / cell)) + 1)
        occ = np.zeros((h, w), dtype=bool)
        ix = np.clip(np.rint((xy_pts[:, 0] - min_xy[0]) / cell).astype(np.int64), 0, w - 1)
        iy = np.clip(np.rint((xy_pts[:, 1] - min_xy[1]) / cell).astype(np.int64), 0, h - 1)
        occ[iy, ix] = True
        big = np.float32(1000000000.0)
        g0 = np.where(occ, np.float32(0.0), big)
        xs = np.arange(w, dtype=np.float32)
        dx2 = (xs[:, None] - xs[None, :]) ** 2
        d1 = np.min(g0[:, None, :] + dx2[None, :, :], axis=2)
        ys = np.arange(h, dtype=np.float32)
        dy2 = (ys[:, None] - ys[None, :]) ** 2
        dt_sq = np.min(d1[None, :, :] + dy2[:, :, None], axis=1) * np.float32(cell * cell)
        return (dt_sq, float(min_xy[0]), float(min_xy[1]), float(cell), h, w)

    def score_edt(tx, ty, yaw, xy_ds, model_x, model_y, dt_sq, x0, y0, cell, h, w, cap_sq):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        mx = tx + c * model_x - s * model_y
        my = ty + s * model_x + c * model_y
        fx = (mx - x0) / cell
        fy = (my - y0) / cell
        oob = (fx < -0.5) | (fx > float(w) - 0.5) | (fy < -0.5) | (fy > float(h) - 0.5)
        ix = np.clip(np.rint(fx).astype(np.int64), 0, w - 1)
        iy = np.clip(np.rint(fy).astype(np.int64), 0, h - 1)
        d_m2p_sq = np.where(oob, cap_sq, np.minimum(dt_sq[iy, ix], cap_sq))
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def score_exact(tx, ty, yaw, xy_ds, model_xy, cap_sq):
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
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def pick_distinct(cands, max_n, yaw_tol=0.12, xy_tol=0.025):
        cands.sort(key=lambda item: item[0])
        chosen = []
        for item in cands:
            is_dup = False
            for prev in chosen:
                if abs(norm_angle(item[3] - prev[3])) <= yaw_tol and math.hypot(item[1] - prev[1], item[2] - prev[2]) <= xy_tol:
                    is_dup = True
                    break
            if not is_dup:
                chosen.append(item)
                if len(chosen) >= max_n:
                    break
        return chosen

    def fit_tool_fast(pts):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        pts = largest_cluster_xy(pts, cell=0.03)
        if len(pts) < 10:
            return None
        for rad in (0.32, 0.26):
            med_xy = np.median(pts[:, :2], axis=0)
            r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
            kept = pts[r_xy < rad]
            if len(kept) >= 10:
                pts = kept
        z_vals = pts[:, 2]
        z_lo = float(np.percentile(z_vals, 1))
        z_hi = float(np.percentile(z_vals, 99))
        if z_hi - z_lo > 0.06:
            z_top_raw = estimate_z_top(z_vals)
            kept = pts[(z_vals >= z_top_raw - 0.055) & (z_vals <= z_top_raw + 0.015)]
            if len(kept) >= 10:
                pts = kept
                z_vals = pts[:, 2]
        z_top = estimate_z_top(z_vals)
        tool_z = z_top - 0.025
        top_pts = pts[(pts[:, 2] >= z_top - 0.015) & (pts[:, 2] <= z_top + 0.012)]
        use_xy = pts[:, :2]
        if len(top_pts) >= 30:
            sx = float(np.percentile(top_pts[:, 0], 98) - np.percentile(top_pts[:, 0], 2))
            sy = float(np.percentile(top_pts[:, 1], 98) - np.percentile(top_pts[:, 1], 2))
            if math.hypot(sx, sy) >= 0.14:
                use_xy = top_pts[:, :2]
        xy_coarse = voxel_downsample_2d(use_xy, 0.008)
        xy_fine = voxel_downsample_2d(use_xy, 0.004)
        if len(xy_coarse) < 8:
            xy_coarse = use_xy
        if len(xy_fine) < 8:
            xy_fine = use_xy
        dt_sq, x0, y0, edt_cell, h, w = build_edt(xy_fine, 0.004, 0.045)
        model_coarse = make_l_model(11, 4, 4, 9)
        model_fine = make_l_model(21, 7, 7, 18)
        mc_x = model_coarse[:, 0]
        mc_y = model_coarse[:, 1]
        mf_x = model_fine[:, 0]
        mf_y = model_fine[:, 1]
        yaw_list = [float(y) for y in np.linspace(-math.pi, math.pi, 120, endpoint=False)]
        pts_c = xy_coarse - np.mean(xy_coarse, axis=0)
        if len(pts_c) >= 3:
            cov = pts_c.T @ pts_c / float(len(pts_c))
            eigvals, eigvecs = np.linalg.eigh(cov)
            pca_ang = math.atan2(float(eigvecs[1, 1]), float(eigvecs[0, 1]))
            for k in range(4):
                yaw_list.append(norm_angle(pca_ang + k * 0.5 * math.pi))
        obb_scores = []
        for ang in np.linspace(0.0, 0.5 * math.pi, 90, endpoint=False):
            af = float(ang)
            ca = math.cos(af)
            sa = math.sin(af)
            rx = ca * xy_coarse[:, 0] + sa * xy_coarse[:, 1]
            ry = -sa * xy_coarse[:, 0] + ca * xy_coarse[:, 1]
            bw = float(np.percentile(rx, 99.5) - np.percentile(rx, 0.5))
            bh = float(np.percentile(ry, 99.5) - np.percentile(ry, 0.5))
            obb_scores.append((bw * bh, af))
        obb_scores.sort(key=lambda item: item[0])
        obb_bases = []
        for area, af in obb_scores:
            if all((abs(norm_angle(af - b)) > 0.08 for b in obb_bases)):
                obb_bases.append(af)
                if len(obb_bases) >= 2:
                    break
        for b in obb_bases:
            for k in range(4):
                yaw_list.append(norm_angle(b + k * 0.5 * math.pi))
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        cx_med = float(np.median(xy_coarse[:, 0]))
        cy_med = float(np.median(xy_coarse[:, 1]))
        cap_coarse = 0.035 * 0.035
        cands = []
        for yw in yaw_list:
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            anchors = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (x_hi - 0.2, y_lo + 0.025), (x_lo, y_lo + 0.025), (x_hi - 0.2, y_hi - 0.1), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705), (c * cx_med + s * cy_med - 0.12045, -s * cx_med + c * cy_med - 0.01705)]
            for lx0, ly0 in anchors:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = score_edt(tx, ty, yw, xy_coarse, mc_x, mc_y, dt_sq, x0, y0, edt_cell, h, w, cap_coarse)
                cands.append((sc, tx, ty, yw))
        seeds = pick_distinct(cands, 8)
        refined_edt = []
        for init_sc, tx, ty, yw in seeds:
            cur_tx = tx
            cur_ty = ty
            cur_yaw = yw
            step_xy = 0.01
            step_yaw = 0.045
            for r_idx in range(7):
                if r_idx < 2:
                    cap_sq = 0.028 * 0.028
                elif r_idx < 5:
                    cap_sq = 0.015 * 0.015
                else:
                    cap_sq = 0.01 * 0.01
                best_sc = score_edt(cur_tx, cur_ty, cur_yaw, xy_fine, mf_x, mf_y, dt_sq, x0, y0, edt_cell, h, w, cap_sq)
                improved = True
                tries = 0
                while improved and tries < 4:
                    improved = False
                    tries += 1
                    b_tx = cur_tx
                    b_ty = cur_ty
                    b_yaw = cur_yaw
                    for dx in (-step_xy, 0.0, step_xy):
                        for dy in (-step_xy, 0.0, step_xy):
                            for dyaw in (-step_yaw, 0.0, step_yaw):
                                if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                                    continue
                                sc = score_edt(b_tx + dx, b_ty + dy, b_yaw + dyaw, xy_fine, mf_x, mf_y, dt_sq, x0, y0, edt_cell, h, w, cap_sq)
                                if sc < best_sc:
                                    best_sc = sc
                                    cur_tx = b_tx + dx
                                    cur_ty = b_ty + dy
                                    cur_yaw = b_yaw + dyaw
                                    improved = True
                step_xy *= 0.5
                step_yaw *= 0.5
            eval_sc = score_edt(cur_tx, cur_ty, cur_yaw, xy_fine, mf_x, mf_y, dt_sq, x0, y0, edt_cell, h, w, 0.012 * 0.012)
            refined_edt.append((eval_sc, cur_tx, cur_ty, norm_angle(cur_yaw)))
        top_edt = pick_distinct(refined_edt, 3, yaw_tol=0.08, xy_tol=0.015)
        cap_exact = 0.012 * 0.012
        final_list = []
        for init_sc, tx, ty, yw in top_edt:
            cur_tx = tx
            cur_ty = ty
            cur_yaw = yw
            step_xy = 0.002
            step_yaw = 0.012
            for r_idx in range(5):
                best_sc = score_exact(cur_tx, cur_ty, cur_yaw, xy_fine, model_fine, cap_exact)
                improved = True
                tries = 0
                while improved and tries < 2:
                    improved = False
                    tries += 1
                    b_tx = cur_tx
                    b_ty = cur_ty
                    b_yaw = cur_yaw
                    for dx in (-step_xy, 0.0, step_xy):
                        for dy in (-step_xy, 0.0, step_xy):
                            for dyaw in (-step_yaw, 0.0, step_yaw):
                                if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                                    continue
                                sc = score_exact(b_tx + dx, b_ty + dy, b_yaw + dyaw, xy_fine, model_fine, cap_exact)
                                if sc < best_sc:
                                    best_sc = sc
                                    cur_tx = b_tx + dx
                                    cur_ty = b_ty + dy
                                    cur_yaw = b_yaw + dyaw
                                    improved = True
                step_xy *= 0.5
                step_yaw *= 0.5
            eval_sc = score_exact(cur_tx, cur_ty, cur_yaw, xy_fine, model_fine, cap_exact)
            final_list.append((eval_sc, cur_tx, cur_ty, norm_angle(cur_yaw)))
        final_list.sort(key=lambda item: item[0])
        chosen = final_list[0]
        if abs(chosen[3]) > 1.25:
            min_sc = chosen[0]
            near_best = [it for it in final_list if it[0] <= min_sc + 1e-05 and abs(it[3]) <= 1.25]
            if near_best:
                chosen = min(near_best, key=lambda item: abs(item[3]))
        return (np.array([chosen[1], chosen[2], tool_z], dtype=float), float(chosen[3]))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        c_xyz = np.asarray(cube_res[0], dtype=float).reshape(-1)
        if len(c_xyz) >= 3 and bool(np.all(np.isfinite(c_xyz[:3]))):
            ctx['cube_xyz'] = c_xyz[:3].copy()
            ctx['cube_yaw'] = float(cube_res[1])
    if 'cube_xyz' not in ctx:
        raw_blue = robot.color_points('blue')
        if raw_blue is not None:
            bpts = np.asarray(raw_blue, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and (len(bpts) >= 5):
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                if len(bpts) >= 5:
                    bpts = largest_cluster_xy(bpts, cell=0.025)
                    bmed = np.median(bpts[:, :2], axis=0)
                    bkeep = np.linalg.norm(bpts[:, :2] - bmed, axis=1) < 0.06
                    if int(np.sum(bkeep)) >= 5:
                        bpts = bpts[bkeep]
                    bz_top = estimate_z_top(bpts[:, 2])
                    ctx['cube_xyz'] = np.array([float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), bz_top - 0.02], dtype=float)
                    ctx['cube_yaw'] = 0.0
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_tool_fast(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.asarray(red_res[0], dtype=float).reshape(-1)
            if len(r_xyz) >= 3 and bool(np.all(np.isfinite(r_xyz[:3]))):
                r_yaw = norm_angle(float(red_res[1]))
                c = math.cos(r_yaw)
                s = math.sin(r_yaw)
                ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
                oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
                tool_xyz = np.array([ox, oy, 0.025], dtype=float)
                tool_yaw = r_yaw
    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw) if tool_yaw is not None else None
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