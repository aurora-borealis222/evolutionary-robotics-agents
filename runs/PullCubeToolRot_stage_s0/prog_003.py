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

    def make_l_pts(inset, nx_s, ny_s, nx_h, ny_h):
        xs = np.linspace(inset, 0.15 - inset, nx_s)
        ys = np.linspace(-0.025 + inset, 0.025 - inset, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.15 + inset, 0.2 - inset, nx_h)
        yh = np.linspace(-0.025 + inset, 0.1 - inset, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def build_dt(xy, cell, pad, cap):
        min_x = float(np.min(xy[:, 0])) - pad
        min_y = float(np.min(xy[:, 1])) - pad
        max_x = float(np.max(xy[:, 0])) + pad
        max_y = float(np.max(xy[:, 1])) + pad
        w = int(math.ceil((max_x - min_x) / cell)) + 1
        h = int(math.ceil((max_y - min_y) / cell)) + 1
        occ = np.zeros((h, w), dtype=bool)
        ix = np.clip(np.floor((xy[:, 0] - min_x) / cell).astype(np.int64), 0, w - 1)
        iy = np.clip(np.floor((xy[:, 1] - min_y) / cell).astype(np.int64), 0, h - 1)
        occ[iy, ix] = True
        big = 1000000.0
        d2 = np.where(occ, 0.0, big)
        r = int(math.ceil(cap / cell))
        rx = min(r, w - 1)
        ry = min(r, h - 1)
        d2x = d2.copy()
        for k in range(1, rx + 1):
            kv = float(k * k)
            d2x[:, k:] = np.minimum(d2x[:, k:], d2[:, :-k] + kv)
            d2x[:, :-k] = np.minimum(d2x[:, :-k], d2[:, k:] + kv)
        d2y = d2x.copy()
        for k in range(1, ry + 1):
            kv = float(k * k)
            d2y[k:, :] = np.minimum(d2y[k:, :], d2x[:-k, :] + kv)
            d2y[:-k, :] = np.minimum(d2y[:-k, :], d2x[k:, :] + kv)
        cap_sq = cap * cap
        d2_grid = np.minimum(d2y * (cell * cell), cap_sq)
        return (d2_grid, min_x, min_y, cell, cap_sq)

    def eval_pose(tx, ty, yaw, xy_ds, model_xy, dt_info):
        d2_grid, gx0, gy0, cell, cap_sq = dt_info
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_d2m = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        mx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
        my = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
        ix = np.floor((mx - gx0) / cell).astype(np.int64)
        iy = np.floor((my - gy0) / cell).astype(np.int64)
        gh, gw = d2_grid.shape
        valid = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
        d_m2d = np.full(len(mx), cap_sq, dtype=float)
        if np.any(valid):
            d_m2d[valid] = d2_grid[iy[valid], ix[valid]]
        return float(np.mean(d_d2m) + np.mean(d_m2d))

    def keep_main_cluster(pts):
        med_xy = np.median(pts[:, :2], axis=0)
        dists = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
        near = pts[dists < 1.0]
        if len(near) >= 10:
            pts = near
        cell = 0.025
        xy = pts[:, :2]
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        coord_to_u = {}
        u_coords = []
        for ui in range(len(uniq)):
            uk = int(uniq[ui])
            cx = uk // stride
            cy = uk - cx * stride
            coord_to_u[cx, cy] = ui
            u_coords.append((cx, cy))
        visited = set()
        comps = []
        for ui in range(len(uniq)):
            coord = u_coords[ui]
            if coord in visited:
                continue
            queue = [coord]
            visited.add(coord)
            c_us = []
            c_cells = []
            c_cnt = 0
            while queue:
                cx, cy = queue.pop()
                cui = coord_to_u[cx, cy]
                c_us.append(cui)
                c_cells.append((cx, cy))
                c_cnt += int(cnt[cui])
                for ddx in (-1, 0, 1):
                    for ddy in (-1, 0, 1):
                        if ddx == 0 and ddy == 0:
                            continue
                        nb = (cx + ddx, cy + ddy)
                        if nb in coord_to_u and nb not in visited:
                            visited.add(nb)
                            queue.append(nb)
            comps.append((c_cnt, c_us, c_cells))
        if not comps:
            return pts
        comps.sort(key=lambda item: item[0], reverse=True)
        main_cnt = comps[0][0]
        main_us = list(comps[0][1])
        main_cells = set(comps[0][2])
        if len(comps) > 1:
            min_merge = max(2, int(0.08 * main_cnt))
            for c_cnt, c_us, c_cells in comps[1:]:
                if c_cnt < min_merge:
                    continue
                is_close = False
                for cx, cy in c_cells:
                    for ddx in (-2, -1, 0, 1, 2):
                        for ddy in (-2, -1, 0, 1, 2):
                            if (cx + ddx, cy + ddy) in main_cells:
                                is_close = True
                                break
                        if is_close:
                            break
                    if is_close:
                        break
                if is_close:
                    main_us.extend(c_us)
                    main_cells.update(c_cells)
        keep_u = np.zeros(len(uniq), dtype=bool)
        keep_u[np.array(main_us, dtype=np.int64)] = True
        return pts[keep_u[inv]]

    def find_z_top(z_vals):
        z_lo = float(np.min(z_vals))
        z_hi = float(np.max(z_vals))
        if z_hi - z_lo < 0.004:
            return float(np.median(z_vals))
        bw = 0.003
        nb = max(1, int(math.ceil((z_hi - z_lo) / bw)) + 1)
        hist, edges = np.histogram(z_vals, bins=nb, range=(z_lo, z_lo + nb * bw))
        pmax = int(np.max(hist))
        thr = max(2, int(0.12 * pmax))
        top_idx = int(np.argmax(hist))
        for bi in range(len(hist) - 1, -1, -1):
            if int(hist[bi]) >= thr:
                top_idx = bi
                break
        z_approx = 0.5 * float(edges[top_idx] + edges[top_idx + 1])
        band = z_vals[(z_vals >= z_approx - 0.012) & (z_vals <= z_approx + 0.01)]
        if len(band) >= 10:
            return float(np.median(band))
        return z_approx

    def coarse_search(angles, xy_coarse, model_coarse, dt_coarse, max_keep):
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        all_cands = []
        for yaw in angles:
            yw = float(yaw)
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            rm_x = c * cx_mean + s * cy_mean
            rm_y = -s * cx_mean + c * cy_mean
            loc_cands = ((0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (rm_x - 0.12045, rm_y - 0.01705), (x_hi - 0.2, y_hi - 0.1), (x_hi - 0.2, y_lo + 0.025), (x_lo, y_lo + 0.025))
            best_a_sc = 1000000000.0
            best_a_pose = None
            for lx0, ly0 in loc_cands:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = eval_pose(tx, ty, yw, xy_coarse, model_coarse, dt_coarse)
                if sc < best_a_sc:
                    best_a_sc = sc
                    best_a_pose = (best_a_sc, tx, ty, yw)
            all_cands.append(best_a_pose)
        all_cands.sort(key=lambda item: item[0])
        chosen = []
        for sc, tx, ty, yw in all_cands:
            diverse = True
            for cs, ctx_p, cty_p, cyw_p in chosen:
                dyw = abs(norm_angle(yw - cyw_p))
                dxy = math.hypot(tx - ctx_p, ty - cty_p)
                if dyw < 0.1 and dxy < 0.02:
                    diverse = False
                    break
            if diverse:
                chosen.append((sc, tx, ty, yw))
                if len(chosen) >= max_keep:
                    break
        return chosen

    def refine_pose(tx, ty, yaw, xy_ds, model_xy, dt_info, scales):
        best_tx = tx
        best_ty = ty
        best_yaw = yaw
        best_sc = eval_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, dt_info)
        for step_xy, step_yaw in scales:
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
                            sc = eval_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_ds, model_xy, dt_info)
                            if sc < best_sc:
                                best_sc = sc
                                best_tx = cur_tx + dx
                                best_ty = cur_ty + dy
                                best_yaw = cur_yaw + dyaw
                                improved = True
        return (best_sc, best_tx, best_ty, norm_angle(best_yaw))

    def estimate_tool_from_pts(pts):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        pts = keep_main_cluster(pts)
        if len(pts) < 10:
            return None
        med_z = float(np.median(pts[:, 2]))
        z_keep = pts[np.abs(pts[:, 2] - med_z) < 0.08]
        if len(z_keep) >= 10:
            pts = z_keep
        z_top_est = find_z_top(pts[:, 2])
        tool_z = z_top_est - 0.025
        top_pts = pts[(pts[:, 2] >= z_top_est - 0.012) & (pts[:, 2] <= z_top_est + 0.01)]
        top_diag = 0.0
        if len(top_pts) >= 20:
            top_span = np.ptp(top_pts[:, :2], axis=0)
            top_diag = float(math.hypot(float(top_span[0]), float(top_span[1])))
        body_pts = pts[(pts[:, 2] >= z_top_est - 0.046) & (pts[:, 2] <= z_top_est + 0.012)]
        if len(top_pts) >= 30 and top_diag >= 0.19:
            fit_xy = top_pts[:, :2]
        elif len(body_pts) >= 15:
            fit_xy = body_pts[:, :2]
        else:
            fit_xy = pts[:, :2]
        xy_coarse = voxel_downsample_2d(fit_xy, 0.008)
        xy_fine = voxel_downsample_2d(fit_xy, 0.004)
        model_coarse = make_l_pts(0.003, 15, 5, 5, 12)
        model_fine = make_l_pts(0.0015, 26, 9, 9, 21)
        dt_coarse = build_dt(xy_coarse, 0.004, 0.14, 0.04)
        dt_fine = build_dt(xy_fine, 0.0025, 0.14, 0.03)
        dt_tight = build_dt(xy_fine, 0.0025, 0.14, 0.018)
        in_angles = np.linspace(-1.26, 1.26, 65)
        coarse_cands = coarse_search(in_angles, xy_coarse, model_coarse, dt_coarse, 8)
        stage_a_scales = ((0.008, 0.04), (0.004, 0.02), (0.002, 0.01), (0.001, 0.005))
        refined = []
        for sc0, tx0, ty0, yw0 in coarse_cands:
            refined.append(refine_pose(tx0, ty0, yw0, xy_fine, model_fine, dt_fine, stage_a_scales))
        refined.sort(key=lambda item: item[0])
        best_sc, best_tx, best_ty, best_yaw = refined[0]
        if math.sqrt(best_sc * 0.5) > 0.008:
            out_angles = np.concatenate((np.linspace(-math.pi, -1.26, 24, endpoint=False), np.linspace(1.26, math.pi, 24, endpoint=False)))
            out_cands = coarse_search(out_angles, xy_coarse, model_coarse, dt_coarse, 4)
            out_best = None
            for sc0, tx0, ty0, yw0 in out_cands:
                res = refine_pose(tx0, ty0, yw0, xy_fine, model_fine, dt_fine, stage_a_scales)
                if out_best is None or res[0] < out_best[0]:
                    out_best = res
            if out_best is not None and out_best[0] < 0.65 * best_sc:
                refined = [out_best] + refined[:1]
                best_sc, best_tx, best_ty, best_yaw = out_best
        stage_b_scales = ((0.0015, 0.006), (0.00075, 0.003), (0.000375, 0.0015))
        best_tight = None
        for sc_a, tx_a, ty_a, yw_a in refined[:2]:
            res = refine_pose(tx_a, ty_a, yw_a, xy_fine, model_fine, dt_tight, stage_b_scales)
            if best_tight is None or res[0] < best_tight[0]:
                best_tight = res
        best_tx, best_ty, best_yaw = (best_tight[1], best_tight[2], best_tight[3])
        return (np.array([best_tx, best_ty, tool_z], dtype=float), float(norm_angle(best_yaw)))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        try:
            raw_blue = robot.color_points('blue')
            if raw_blue is not None:
                bpts = np.asarray(raw_blue, dtype=float)
                if bpts.ndim == 2 and bpts.shape[1] >= 3 and (len(bpts) >= 5):
                    bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                    if len(bpts) >= 5:
                        bpts = keep_main_cluster(bpts)
                        bz_top = find_z_top(bpts[:, 2])
                        bxy_mid = 0.5 * (np.min(bpts[:, :2], axis=0) + np.max(bpts[:, :2], axis=0))
                        ctx['cube_xyz'] = np.array([float(bxy_mid[0]), float(bxy_mid[1]), bz_top - 0.02], dtype=float)
                        ctx['cube_yaw'] = 0.0
        except Exception:
            pass
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = estimate_tool_from_pts(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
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