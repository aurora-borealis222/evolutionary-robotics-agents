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

    def wrap_angle(a):
        return math.atan2(math.sin(a), math.cos(a))

    def build_l_model(nx_s, ny_s, nx_h, ny_h, inset):
        xs = np.linspace(inset, 0.2 - inset, nx_s)
        ys = np.linspace(-0.025 + inset, 0.025 - inset, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.15 + inset, 0.2 - inset, nx_h)
        yh = np.linspace(0.025 + inset, 0.1 - inset, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def downsample_2d(xy, cell):
        if len(xy) == 0:
            return np.zeros((0, 2), dtype=float)
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq_unused, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        sx = np.bincount(inv, weights=xy[:, 0]) / cnt
        sy = np.bincount(inv, weights=xy[:, 1]) / cnt
        return np.column_stack((sx, sy))

    def connected_components_2d(xy, cell):
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq_k, counts = np.unique(keys, return_counts=True)
        occ = {}
        for k_val, c_val in zip(uniq_k, counts):
            occ[int(k_val)] = int(c_val)
        visited = set()
        comps = []
        for start_k in occ:
            if start_k in visited:
                continue
            comp = []
            queue = [start_k]
            visited.add(start_k)
            pt_total = 0
            while queue:
                cur = queue.pop()
                comp.append(cur)
                pt_total += occ[cur]
                cx_i = cur // stride
                cy_i = cur % stride
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        if ox == 0 and oy == 0:
                            continue
                        nb = (cx_i + ox) * stride + (cy_i + oy)
                        if nb in occ and nb not in visited:
                            visited.add(nb)
                            queue.append(nb)
            comps.append((len(comp), pt_total, comp))
        return (keys, comps)

    def filter_main_cluster(pts):
        keys, comps = connected_components_2d(pts[:, :2], 0.03)
        if comps:
            comps.sort(key=lambda item: (item[0], item[1]), reverse=True)
            best_len, best_cnt, best_comp = comps[0]
            if best_len >= 2:
                kept_keys = list(best_comp)
                mask_main = np.isin(keys, np.array(kept_keys, dtype=np.int64))
                if int(np.sum(mask_main)) >= 10:
                    main_pts = pts[mask_main]
                    span_main = float(np.linalg.norm(np.max(main_pts[:, :2], axis=0) - np.min(main_pts[:, :2], axis=0)))
                    if span_main < 0.17 and len(comps) > 1:
                        main_c = np.median(main_pts[:, :2], axis=0)
                        for clen, ccnt, ckeys in comps[1:]:
                            if clen < 2 or ccnt < 5:
                                continue
                            cmask = np.isin(keys, np.array(ckeys, dtype=np.int64))
                            if int(np.sum(cmask)) == 0:
                                continue
                            cc = np.median(pts[cmask, :2], axis=0)
                            if float(np.linalg.norm(cc - main_c)) < 0.15:
                                kept_keys.extend(ckeys)
                        mask_main = np.isin(keys, np.array(kept_keys, dtype=np.int64))
                    pts = pts[mask_main]
        if len(pts) >= 25:
            xy2 = pts[:, :2]
            gcell = 0.015
            gx0 = float(np.min(xy2[:, 0]))
            gy0 = float(np.min(xy2[:, 1]))
            gix = np.floor((xy2[:, 0] - gx0) / gcell).astype(np.int64)
            giy = np.floor((xy2[:, 1] - gy0) / gcell).astype(np.int64)
            gstride = int(np.max(giy)) + 10
            gkeys = gix * gstride + giy
            gocc = set((int(k) for k in np.unique(gkeys)))
            good = []
            for k in gocc:
                cx_i = k // gstride
                cy_i = k % gstride
                nb_cnt = 0
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        if ox == 0 and oy == 0:
                            continue
                        if (cx_i + ox) * gstride + (cy_i + oy) in gocc:
                            nb_cnt += 1
                if nb_cnt >= 1:
                    good.append(k)
            if len(good) >= 6:
                mask2 = np.isin(gkeys, np.array(good, dtype=np.int64))
                if int(np.sum(mask2)) >= 15:
                    pts = pts[mask2]
        return pts

    def estimate_top_z(pts, min_frac, fallback_pct):
        z_vals = pts[:, 2]
        n_pts = len(z_vals)
        z_lo = float(np.percentile(z_vals, 20))
        z_hi = float(np.percentile(z_vals, 99))
        if z_hi - z_lo < 0.004:
            return float(np.median(z_vals))
        n_bins = max(21, min(121, int(math.ceil((z_hi - z_lo + 0.006) / 0.002)) + 1))
        z_grid = np.linspace(z_lo - 0.002, z_hi + 0.004, n_bins)
        half_w = 0.004
        counts = np.empty(len(z_grid), dtype=np.int64)
        for i in range(len(z_grid)):
            counts[i] = int(np.sum(np.abs(z_vals - float(z_grid[i])) <= half_w))
        max_cnt = int(np.max(counts))
        min_req = max(8, int(min_frac * n_pts), int(0.25 * max_cnt))
        best_zg = None
        for i in range(len(z_grid) - 1, -1, -1):
            c_i = int(counts[i])
            if c_i < min_req:
                continue
            left_ok = i == 0 or c_i >= int(counts[i - 1])
            right_ok = i == len(z_grid) - 1 or c_i >= int(counts[i + 1])
            if left_ok and right_ok:
                best_zg = float(z_grid[i])
                break
        if best_zg is None:
            best_idx = int(np.argmax(counts))
            if int(counts[best_idx]) >= 6:
                best_zg = float(z_grid[best_idx])
        if best_zg is not None:
            near = z_vals[np.abs(z_vals - best_zg) <= 0.006]
            if len(near) >= 6:
                return float(np.median(near))
        return float(np.percentile(z_vals, fallback_pct))

    def convex_hull_2d(xy):
        if len(xy) <= 2:
            return xy
        order = sorted(((float(p[0]), float(p[1])) for p in xy))
        uniq = [order[0]]
        for p in order[1:]:
            if abs(p[0] - uniq[-1][0]) > 1e-07 or abs(p[1] - uniq[-1][1]) > 1e-07:
                uniq.append(p)
        if len(uniq) <= 2:
            return np.array(uniq, dtype=float)

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        lower = []
        for p in uniq:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(uniq):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
                upper.pop()
            upper.append(p)
        return np.array(lower[:-1] + upper[:-1], dtype=float)

    def candidate_principal_yaws(xy):
        cands = []
        hull = convex_hull_2d(xy)
        if len(hull) >= 3:
            best_area = 1000000000.0
            best_ang = 0.0
            nh = len(hull)
            for idx in range(nh):
                p0 = hull[idx]
                p1 = hull[(idx + 1) % nh]
                dx = float(p1[0] - p0[0])
                dy = float(p1[1] - p0[1])
                if dx * dx + dy * dy < 1e-10:
                    continue
                ang = math.atan2(dy, dx)
                c = math.cos(ang)
                s = math.sin(ang)
                rx = c * hull[:, 0] + s * hull[:, 1]
                ry = -s * hull[:, 0] + c * hull[:, 1]
                area = float((np.max(rx) - np.min(rx)) * (np.max(ry) - np.min(ry)))
                if area < best_area:
                    best_area = area
                    best_ang = ang
            for k in range(4):
                cands.append(wrap_angle(best_ang + k * 0.5 * math.pi))
        if len(xy) >= 6:
            mu = np.mean(xy, axis=0)
            d = xy - mu
            cov = d.T @ d / float(len(xy))
            vals, vecs = np.linalg.eigh(cov)
            v = vecs[:, 1]
            ang_pca = math.atan2(float(v[1]), float(v[0]))
            for k in range(4):
                cands.append(wrap_angle(ang_pca + k * 0.5 * math.pi))
        return cands

    def build_dist_grid(xy, res, pad, cap_dist):
        min_x = float(np.min(xy[:, 0])) - pad
        min_y = float(np.min(xy[:, 1])) - pad
        max_x = float(np.max(xy[:, 0])) + pad
        max_y = float(np.max(xy[:, 1])) + pad
        nx = int(math.ceil((max_x - min_x) / res)) + 1
        ny = int(math.ceil((max_y - min_y) / res)) + 1
        if nx <= 0 or ny <= 0 or nx * ny > 250000:
            return None
        cap_sq = cap_dist * cap_dist
        dist_sq = np.full((nx, ny), cap_sq, dtype=float)
        r_cells = int(math.ceil(cap_dist / res))
        ix = np.clip(np.round((xy[:, 0] - min_x) / res).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.round((xy[:, 1] - min_y) / res).astype(np.int64), 0, ny - 1)
        keys = np.unique(ix * ny + iy)
        uix = keys // ny
        uiy = keys % ny
        for ox in range(-r_cells, r_cells + 1):
            ox_m = ox * res
            ox_sq = ox_m * ox_m
            if ox_sq >= cap_sq:
                continue
            tx = uix + ox
            vx = (tx >= 0) & (tx < nx)
            for oy in range(-r_cells, r_cells + 1):
                oy_m = oy * res
                d2 = ox_sq + oy_m * oy_m
                if d2 >= cap_sq:
                    continue
                ty = uiy + oy
                valid = vx & (ty >= 0) & (ty < ny)
                if np.any(valid):
                    gx = tx[valid]
                    gy = ty[valid]
                    dist_sq[gx, gy] = np.minimum(dist_sq[gx, gy], d2)
        return (dist_sq, min_x, min_y, nx, ny)
    lx_c = 0.120454545
    ly_c = 0.017045455

    def origin_from_center(cx, cy, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (cx - (c * lx_c - s * ly_c), cy - (s * lx_c + c * ly_c))

    def center_from_origin(tx, ty, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (tx + (c * lx_c - s * ly_c), ty + (s * lx_c + c * ly_c))

    def score_grid(cx, cy, yaw, xy_ds, model_xy, dist_sq, g_min_x, g_min_y, g_res, g_nx, g_ny, cap_sq, w_out, w_m2p):
        c = math.cos(yaw)
        s = math.sin(yaw)
        tx = cx - (c * lx_c - s * ly_c)
        ty = cy - (s * lx_c + c * ly_c)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d1x = np.maximum(np.maximum(0.0 - lx, lx - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - ly, ly - 0.025), 0.0)
        d2x = np.maximum(np.maximum(0.15 - lx, lx - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - ly, ly - 0.1), 0.0)
        d_out_sq = np.minimum(np.minimum(d1x * d1x + d1y * d1y, d2x * d2x + d2y * d2y), cap_sq)
        wx = tx + (c * model_xy[:, 0] - s * model_xy[:, 1])
        wy = ty + (s * model_xy[:, 0] + c * model_xy[:, 1])
        ix = np.round((wx - g_min_x) / g_res).astype(np.int64)
        iy = np.round((wy - g_min_y) / g_res).astype(np.int64)
        inside = (ix >= 0) & (ix < g_nx) & (iy >= 0) & (iy < g_ny)
        d_m2p_sq = np.full(len(model_xy), cap_sq, dtype=float)
        if np.any(inside):
            d_m2p_sq[inside] = np.minimum(dist_sq[ix[inside], iy[inside]], cap_sq)
        return float(w_out * np.mean(d_out_sq) + w_m2p * np.mean(d_m2p_sq))

    def score_exact(cx, cy, yaw, xy_ds, model_xy, cap_sq, w_out, w_m2p):
        c = math.cos(yaw)
        s = math.sin(yaw)
        tx = cx - (c * lx_c - s * ly_c)
        ty = cy - (s * lx_c + c * ly_c)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d1x = np.maximum(np.maximum(0.0 - lx, lx - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - ly, ly - 0.025), 0.0)
        d2x = np.maximum(np.maximum(0.15 - lx, lx - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - ly, ly - 0.1), 0.0)
        d_out_sq = np.minimum(np.minimum(d1x * d1x + d1y * d1y, d2x * d2x + d2y * d2y), cap_sq)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
        return float(w_out * np.mean(d_out_sq) + w_m2p * np.mean(d_m2p_sq))

    def fit_l_tool(raw_pts):
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 10:
            return None
        pts = pts[:, :3]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 10:
            return None
        med_z = float(np.median(pts[:, 2]))
        pts = pts[np.abs(pts[:, 2] - med_z) < 0.15]
        if len(pts) < 10:
            return None
        pts = filter_main_cluster(pts)
        if len(pts) < 10:
            return None
        z_vals = pts[:, 2]
        z_top_est = estimate_top_z(pts, 0.12, 90)
        tool_z = z_top_est - 0.025
        top_pts = pts[np.abs(z_vals - z_top_est) <= 0.012]
        use_pts = top_pts
        if len(top_pts) >= 25:
            span_top = float(np.linalg.norm(np.percentile(top_pts[:, :2], 98, axis=0) - np.percentile(top_pts[:, :2], 2, axis=0)))
            if span_top < 0.14:
                use_pts = pts[(z_vals >= z_top_est - 0.045) & (z_vals <= z_top_est + 0.015)]
        else:
            use_pts = pts[(z_vals >= z_top_est - 0.045) & (z_vals <= z_top_est + 0.015)]
        if len(use_pts) < 10:
            use_pts = pts
        xy = use_pts[:, :2]
        xy_coarse = downsample_2d(xy, 0.01)
        xy_fine = downsample_2d(xy, 0.005)
        if len(xy_fine) > 400:
            xy_fine = downsample_2d(xy, 0.0065)
        xy_polish = downsample_2d(xy, 0.0065)
        if len(xy_polish) > 260:
            xy_polish = downsample_2d(xy, 0.008)
        if len(xy_coarse) < 8 or len(xy_fine) < 8:
            return None
        model_coarse = build_l_model(16, 5, 5, 6, 0.001)
        model_fine = build_l_model(20, 6, 6, 8, 0.001)
        model_polish = build_l_model(24, 6, 6, 9, 0.0008)
        g_res_c = 0.004
        grid_c = build_dist_grid(xy_coarse, g_res_c, 0.05, 0.036)
        g_res_f = 0.003
        grid_f = build_dist_grid(xy_fine, g_res_f, 0.04, 0.024)
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        cap_coarse = 0.035 * 0.035

        def eval_coarse(ccx, ccy, yw):
            if grid_c is not None:
                return score_grid(ccx, ccy, yw, xy_coarse, model_coarse, grid_c[0], grid_c[1], grid_c[2], g_res_c, grid_c[3], grid_c[4], cap_coarse, 1.0, 1.0)
            return score_exact(ccx, ccy, yw, xy_coarse, model_coarse, cap_coarse, 1.0, 1.0)

        def eval_fine(ccx, ccy, yw, cap_sq, w_out, w_m2p):
            if grid_f is not None:
                return score_grid(ccx, ccy, yw, xy_fine, model_fine, grid_f[0], grid_f[1], grid_f[2], g_res_f, grid_f[3], grid_f[4], cap_sq, w_out, w_m2p)
            return score_exact(ccx, ccy, yw, xy_fine, model_fine, cap_sq, w_out, w_m2p)

        def eval_yaw(yw):
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            loc_list = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - lx_c, -s * cx_mean + c * cy_mean - ly_c), (x_hi - 0.2, y_hi - 0.1), (x_hi - 0.2, y_lo + 0.025), (x_lo, y_lo + 0.025), (x_hi - 0.2, 0.5 * (y_lo + y_hi) - 0.0375), (x_lo, 0.5 * (y_lo + y_hi) - 0.0375)]
            best_sc = 1000000000.0
            best_cx = cx_mean
            best_cy = cy_mean
            for lx0, ly0 in loc_list:
                tx0 = c * lx0 - s * ly0
                ty0 = s * lx0 + c * ly0
                ccx, ccy = center_from_origin(tx0, ty0, yw)
                sc = eval_coarse(ccx, ccy, yw)
                if sc < best_sc:
                    best_sc = sc
                    best_cx = ccx
                    best_cy = ccy
            return (best_sc, best_cx, best_cy)
        in_range = []
        out_range = []
        for yw in candidate_principal_yaws(xy_fine):
            sc, ccx, ccy = eval_yaw(yw)
            if abs(yw) <= 1.31:
                in_range.append((sc, ccx, ccy, yw))
            else:
                out_range.append((sc, ccx, ccy, yw))
        for yaw in np.linspace(-1.31, 1.31, 105):
            yw = float(yaw)
            sc, ccx, ccy = eval_yaw(yw)
            in_range.append((sc, ccx, ccy, yw))
        in_range.sort(key=lambda item: item[0])
        best_in_sc = in_range[0][0]
        combined = list(in_range)
        if best_in_sc > 0.00015:
            for yaw in np.linspace(-math.pi, math.pi, 91):
                yw = wrap_angle(float(yaw))
                if abs(yw) <= 1.31:
                    continue
                sc, ccx, ccy = eval_yaw(yw)
                out_range.append((sc, ccx, ccy, yw))
            out_range.sort(key=lambda item: item[0])
            if out_range and out_range[0][0] < 0.5 * best_in_sc:
                combined = list(out_range) + combined
                combined.sort(key=lambda item: item[0])
        seeds = []
        for sc, ccx, ccy, yw in combined:
            is_distinct = True
            for prev_sc, prev_cx, prev_cy, prev_yw in seeds:
                if abs(wrap_angle(yw - prev_yw)) < 0.12:
                    is_distinct = False
                    break
            if is_distinct:
                seeds.append((sc, ccx, ccy, yw))
            if len(seeds) >= 6:
                break
        cap_fine = 0.02 * 0.02
        refined = []
        for seed_sc, init_cx, init_cy, init_yw in seeds:
            cur_cx = init_cx
            cur_cy = init_cy
            cur_yw = init_yw
            cur_sc = eval_fine(cur_cx, cur_cy, cur_yw, cap_fine, 1.1, 1.0)
            step_xy = 0.012
            step_yw = 0.045
            for round_idx in range(6):
                for pass_idx in range(3):
                    improved = False
                    for dx in (-step_xy, step_xy):
                        sc = eval_fine(cur_cx + dx, cur_cy, cur_yw, cap_fine, 1.1, 1.0)
                        if sc < cur_sc:
                            cur_sc = sc
                            cur_cx += dx
                            improved = True
                    for dy in (-step_xy, step_xy):
                        sc = eval_fine(cur_cx, cur_cy + dy, cur_yw, cap_fine, 1.1, 1.0)
                        if sc < cur_sc:
                            cur_sc = sc
                            cur_cy += dy
                            improved = True
                    for dyw in (-step_yw, step_yw):
                        sc = eval_fine(cur_cx, cur_cy, cur_yw + dyw, cap_fine, 1.1, 1.0)
                        if sc < cur_sc:
                            cur_sc = sc
                            cur_yw += dyw
                            improved = True
                    if not improved:
                        break
                step_xy *= 0.5
                step_yw *= 0.5
            refined.append((cur_sc, cur_cx, cur_cy, cur_yw))
        refined.sort(key=lambda item: item[0])
        cap_polish = 0.015 * 0.015
        best_final_sc = 1000000000.0
        best_cx = refined[0][1]
        best_cy = refined[0][2]
        best_yw = refined[0][3]
        for ref_item in refined[:2]:
            cur_cx = ref_item[1]
            cur_cy = ref_item[2]
            cur_yw = ref_item[3]
            cur_sc = score_exact(cur_cx, cur_cy, cur_yw, xy_polish, model_fine, cap_polish, 1.15, 1.0)
            step_xy = 0.003
            step_yw = 0.02
            for round_idx in range(4):
                improved = True
                tries = 0
                while improved and tries < 3:
                    improved = False
                    tries += 1
                    base_cx = cur_cx
                    base_cy = cur_cy
                    base_yw = cur_yw
                    for dx in (-step_xy, 0.0, step_xy):
                        for dy in (-step_xy, 0.0, step_xy):
                            for dyw in (-step_yw, 0.0, step_yw):
                                if dx == 0.0 and dy == 0.0 and (dyw == 0.0):
                                    continue
                                sc = score_exact(base_cx + dx, base_cy + dy, base_yw + dyw, xy_polish, model_fine, cap_polish, 1.15, 1.0)
                                if sc < cur_sc:
                                    cur_sc = sc
                                    cur_cx = base_cx + dx
                                    cur_cy = base_cy + dy
                                    cur_yw = base_yw + dyw
                                    improved = True
                step_xy *= 0.5
                step_yw *= 0.5
            if cur_sc < best_final_sc:
                best_final_sc = cur_sc
                best_cx = cur_cx
                best_cy = cur_cy
                best_yw = cur_yw
        cur_sc = score_exact(best_cx, best_cy, best_yw, xy_polish, model_polish, 0.012 * 0.012, 1.15, 1.0)
        step_xy = 0.0015
        step_yw = 0.01
        for round_idx in range(3):
            improved = True
            tries = 0
            while improved and tries < 2:
                improved = False
                tries += 1
                base_cx = best_cx
                base_cy = best_cy
                base_yw = best_yw
                for dx in (-step_xy, 0.0, step_xy):
                    for dy in (-step_xy, 0.0, step_xy):
                        for dyw in (-step_yw, 0.0, step_yw):
                            if dx == 0.0 and dy == 0.0 and (dyw == 0.0):
                                continue
                            sc = score_exact(base_cx + dx, base_cy + dy, base_yw + dyw, xy_polish, model_polish, 0.012 * 0.012, 1.15, 1.0)
                            if sc < cur_sc:
                                cur_sc = sc
                                best_cx = base_cx + dx
                                best_cy = base_cy + dy
                                best_yw = base_yw + dyw
                                improved = True
            step_xy *= 0.5
            step_yw *= 0.5
        best_yw = wrap_angle(best_yw)
        tx, ty = origin_from_center(best_cx, best_cy, best_yw)
        return (np.array([tx, ty, tool_z], dtype=float), best_yw)

    def filter_cube_points(bp, hint_xy):
        if len(bp) < 6:
            return bp
        keys, comps = connected_components_2d(bp[:, :2], 0.02)
        if not comps:
            return bp
        if hint_xy is not None:
            best_score = -1.0
            best_mask = None
            for clen, ccnt, ckeys in comps:
                if ccnt < 4:
                    continue
                cmask = np.isin(keys, np.array(ckeys, dtype=np.int64))
                cxy = np.median(bp[cmask, :2], axis=0)
                dist = float(np.linalg.norm(cxy - hint_xy))
                sc = float(ccnt) / (1.0 + dist * 20.0)
                if sc > best_score:
                    best_score = sc
                    best_mask = cmask
            if best_mask is not None:
                return bp[best_mask]
        comps.sort(key=lambda item: (item[1], item[0]), reverse=True)
        cmask = np.isin(keys, np.array(comps[0][2], dtype=np.int64))
        return bp[cmask]
    cube_res = robot.find_color('blue')
    cube_xyz = None
    cube_yaw = 0.0
    hint_xy = None
    if cube_res is not None:
        cube_xyz = np.array(cube_res[0], dtype=float)
        cube_yaw = float(cube_res[1])
        hint_xy = cube_xyz[:2]
    bpts = robot.color_points('blue')
    if bpts is not None:
        bp = np.asarray(bpts, dtype=float)
        if bp.ndim == 2 and bp.shape[1] >= 3 and (len(bp) >= 5):
            bp = bp[:, :3]
            bp = bp[np.all(np.isfinite(bp), axis=1)]
            if len(bp) >= 5:
                bp = filter_cube_points(bp, hint_xy)
                if len(bp) >= 5:
                    med_b = np.median(bp, axis=0)
                    bp = bp[np.linalg.norm(bp[:, :2] - med_b[:2], axis=1) < 0.075]
                if len(bp) >= 5:
                    zb = bp[:, 2]
                    z_top_est_b = estimate_top_z(bp, 0.15, 92)
                    top_b = bp[np.abs(zb - z_top_est_b) <= 0.011]
                    if len(top_b) >= 6:
                        z_top_b = float(np.median(top_b[:, 2]))
                        x0 = float(np.percentile(top_b[:, 0], 2))
                        x1 = float(np.percentile(top_b[:, 0], 98))
                        y0 = float(np.percentile(top_b[:, 1], 2))
                        y1 = float(np.percentile(top_b[:, 1], 98))
                        span_x = x1 - x0
                        span_y = y1 - y0
                        est_z = z_top_b - 0.02
                        if 0.022 <= span_x <= 0.075 and 0.022 <= span_y <= 0.075:
                            est_xy = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)], dtype=float)
                            if cube_xyz is None or float(np.linalg.norm(est_xy - cube_xyz[:2])) < 0.05:
                                cube_xyz = np.array([est_xy[0], est_xy[1], est_z], dtype=float)
                        elif cube_xyz is not None and abs(est_z - float(cube_xyz[2])) < 0.03:
                            cube_xyz = np.array([float(cube_xyz[0]), float(cube_xyz[1]), est_z], dtype=float)
                        elif cube_xyz is None:
                            cube_xyz = np.array([float(np.median(top_b[:, 0])), float(np.median(top_b[:, 1])), est_z], dtype=float)
                    elif cube_xyz is None:
                        cube_xyz = np.array([float(np.median(bp[:, 0])), float(np.median(bp[:, 1])), z_top_est_b - 0.02], dtype=float)
    if cube_xyz is not None:
        ctx['cube_xyz'] = cube_xyz
        ctx['cube_yaw'] = cube_yaw
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        fit = fit_l_tool(raw_pts)
        if fit is not None:
            tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = wrap_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * lx_c - s * ly_c)
            oy = float(r_xyz[1]) - (s * lx_c + c * ly_c)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw
    if tool_xyz is not None:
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
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is None:
        blue_res = robot.find_color('blue')
        if blue_res is None:
            return
        cube_xyz = np.array(blue_res[0], dtype=float)
        ctx['cube_xyz'] = cube_xyz
    cube_xy = np.asarray(cube_xyz[:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))
    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hovers = [z_grasp + 0.12, z_grasp + 0.09, z_grasp + 0.065]
    z_base = max(z_grasp + 0.008, 0.03)
    z_hooks = [z_base, z_base + 0.006, z_base + 0.012, max(z_grasp + 0.004, 0.028)]
    candidates = [(0.102, 0.0625, 0.1), (0.106, 0.0625, 0.08), (0.102, 0.0625, 0.04), (0.106, 0.0625, 0.14), (0.098, 0.0625, 0.1), (0.108, 0.0625, 0.0), (0.112, 0.0625, 0.1), (0.112, 0.0625, 0.04), (0.112, 0.0625, 0.0), (0.112, 0.0625, 0.18), (0.116, 0.0625, 0.08), (0.116, 0.0625, 0.0), (0.12, 0.0625, 0.08), (0.12, 0.0625, 0.0), (0.124, 0.0625, 0.04), (0.124, 0.0625, 0.0), (0.127, 0.0625, 0.0)]
    seen = set(candidates)
    for lx_c in (0.126, 0.12, 0.114, 0.108, 0.1):
        for ly_c in (0.0625, 0.066, 0.059):
            for delta in (0.22, -0.06, 0.3, -0.14, 0.4, -0.22, 0.5, -0.32, -0.42, 0.6):
                item = (lx_c, ly_c, delta)
                if item not in seen:
                    seen.add(item)
                    candidates.append(item)
    for lx_c, ly_c, delta in candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        phi = norm_angle(phi_radial + delta)
        yaw_cmd = norm_angle(phi + grip_offset)
        c = math.cos(phi)
        s = math.sin(phi)
        tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
        tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
        if float(math.hypot(tcp_x - float(base_xy[0]), tcp_y - float(base_xy[1]))) < 0.22:
            continue
        hover_ok = False
        for z_hover in z_hovers:
            if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                hover_ok = True
                break
        if not hover_ok:
            continue
        for z_hook in z_hooks:
            if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                ctx['hook_phi'] = phi
                ctx['hook_yaw_cmd'] = yaw_cmd
                ctx['hook_z'] = z_hook
                ctx['hook_lx_c'] = lx_c
                return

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