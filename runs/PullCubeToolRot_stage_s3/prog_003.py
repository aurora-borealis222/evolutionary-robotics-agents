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

    def downsample_2d(xy, cell, min_count):
        if len(xy) == 0:
            return np.zeros((0, 2), dtype=float)
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        sx = np.bincount(inv, weights=xy[:, 0]) / cnt
        sy = np.bincount(inv, weights=xy[:, 1]) / cnt
        ds = np.column_stack((sx, sy))
        if min_count > 1:
            keep = cnt >= min_count
            if int(np.sum(keep)) >= 30:
                ds = ds[keep]
        return ds

    def filter_main_cluster(pts):
        xy = pts[:, :2]
        cell = 0.04
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq, cnt = np.unique(keys, return_counts=True)
        best_k = int(uniq[int(np.argmax(cnt))])
        bix = best_k // stride
        biy = best_k % stride
        seed_x = min_x + (bix + 0.5) * cell
        seed_y = min_y + (biy + 0.5) * cell
        r = np.hypot(xy[:, 0] - seed_x, xy[:, 1] - seed_y)
        pts = pts[r < 0.3]
        if len(pts) < 10:
            return pts
        xy = pts[:, :2]
        gcell = 0.015
        gx0 = float(np.min(xy[:, 0]))
        gy0 = float(np.min(xy[:, 1]))
        gix = np.floor((xy[:, 0] - gx0) / gcell).astype(np.int64)
        giy = np.floor((xy[:, 1] - gy0) / gcell).astype(np.int64)
        gstride = int(np.max(giy)) + 10
        gkeys = gix * gstride + giy
        occ = set((int(k) for k in np.unique(gkeys)))
        good_keys = set()
        for k in occ:
            cx_i = k // gstride
            cy_i = k % gstride
            nb = 0
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if ox == 0 and oy == 0:
                        continue
                    if (cx_i + ox) * gstride + (cy_i + oy) in occ:
                        nb += 1
            if nb >= 1:
                good_keys.add(k)
        if len(good_keys) >= 5:
            mask = np.array([int(k) in good_keys for k in gkeys], dtype=bool)
            if int(np.sum(mask)) >= 10:
                pts = pts[mask]
        return pts

    def pose_score_center(cx, cy, yaw, xy_ds, model_xy, cap_sq):
        lx_c = 0.1204545
        ly_c = 0.0170455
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
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def origin_from_center(cx, cy, yaw):
        lx_c = 0.1204545
        ly_c = 0.0170455
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (cx - (c * lx_c - s * ly_c), cy - (s * lx_c + c * ly_c))

    def center_from_origin(tx, ty, yaw):
        lx_c = 0.1204545
        ly_c = 0.0170455
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (tx + (c * lx_c - s * ly_c), ty + (s * lx_c + c * ly_c))

    def fit_l_tool(raw_pts):
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 10:
            return None
        pts = pts[:, :3]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 10:
            return None
        pts = filter_main_cluster(pts)
        if len(pts) < 10:
            return None
        med_z = float(np.median(pts[:, 2]))
        pts = pts[np.abs(pts[:, 2] - med_z) < 0.06]
        if len(pts) < 10:
            return None
        z_vals = pts[:, 2]
        z_hi = float(np.percentile(z_vals, 95))
        z_lo = float(np.percentile(z_vals, 5))
        search_lo = max(z_lo, z_hi - 0.03)
        z_grid = np.linspace(search_lo, z_hi + 0.002, 18)
        best_z_mode = float(np.percentile(z_vals, 90))
        best_z_cnt = -1
        for zg in z_grid:
            cnt_z = int(np.sum(np.abs(z_vals - float(zg)) <= 0.006))
            if cnt_z >= best_z_cnt:
                best_z_cnt = cnt_z
                best_z_mode = float(zg)
        mode_slice = pts[np.abs(z_vals - best_z_mode) <= 0.01]
        if len(mode_slice) >= 15:
            z_top_est = float(np.median(mode_slice[:, 2]))
        else:
            z_top_est = float(np.percentile(z_vals, 90))
        tool_z = z_top_est - 0.025
        top_pts = pts[np.abs(z_vals - z_top_est) <= 0.015]
        all_tool_pts = pts[z_vals >= z_top_est - 0.042]
        if len(all_tool_pts) < 10:
            all_tool_pts = pts
        use_pts = top_pts if len(top_pts) >= 25 else all_tool_pts
        if len(top_pts) >= 25 and len(all_tool_pts) > len(top_pts):
            t_span = np.ptp(top_pts[:, :2], axis=0)
            a_span = np.ptp(all_tool_pts[:, :2], axis=0)
            if float(np.max(a_span - t_span)) > 0.025:
                use_pts = all_tool_pts
        xy = use_pts[:, :2]
        min_cnt_fine = 1
        if len(xy) >= 400:
            min_cnt_fine = 2
        xy_coarse = downsample_2d(xy, 0.01, 1)
        xy_fine = downsample_2d(xy, 0.0055, min_cnt_fine)
        if len(xy_coarse) < 8 or len(xy_fine) < 8:
            return None
        model_coarse = build_model(12, 4, 4, 10, 0.003)
        model_fine = build_model(18, 6, 6, 15, 0.003)
        lx_c = 0.1204545
        ly_c = 0.0170455
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        cap_coarse = 0.035 * 0.035

        def eval_yaw_candidates(yw, full_anchors):
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 1))
            x_hi = float(np.percentile(rx, 99))
            y_lo = float(np.percentile(ry, 1))
            y_hi = float(np.percentile(ry, 99))
            loc_list = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - lx_c, -s * cx_mean + c * cy_mean - ly_c)]
            if full_anchors:
                loc_list.extend([(x_hi - 0.2, y_hi - 0.1), (x_hi - 0.2, y_lo + 0.025), (x_lo, y_lo + 0.025), (x_hi - 0.2, 0.5 * (y_lo + y_hi) - 0.0375)])
            best_sc = 1000000000.0
            best_cx = cx_mean
            best_cy = cy_mean
            for lx0, ly0 in loc_list:
                tx0 = c * lx0 - s * ly0
                ty0 = s * lx0 + c * ly0
                ccx, ccy = center_from_origin(tx0, ty0, yw)
                sc = pose_score_center(ccx, ccy, yw, xy_coarse, model_coarse, cap_coarse)
                if sc < best_sc:
                    best_sc = sc
                    best_cx = ccx
                    best_cy = ccy
            return (best_sc, best_cx, best_cy)
        in_range_list = []
        for yaw in np.linspace(-1.31, 1.31, 61):
            yw = float(yaw)
            sc, ccx, ccy = eval_yaw_candidates(yw, True)
            in_range_list.append((sc, ccx, ccy, yw))
        in_range_list.sort(key=lambda item: item[0])
        best_in_sc = in_range_list[0][0]
        out_range_list = []
        for yaw in np.linspace(-math.pi, math.pi, 73):
            yw = wrap_angle(float(yaw))
            if abs(yw) <= 1.31:
                continue
            sc, ccx, ccy = eval_yaw_candidates(yw, False)
            out_range_list.append((sc, ccx, ccy, yw))
        out_range_list.sort(key=lambda item: item[0])
        combined = list(in_range_list)
        if out_range_list and out_range_list[0][0] < 0.7 * best_in_sc:
            combined = list(out_range_list) + combined
            combined.sort(key=lambda item: item[0])
        seeds = []
        for sc, ccx, ccy, yw in combined:
            is_distinct = True
            for prev_sc, prev_cx, prev_cy, prev_yw in seeds:
                if abs(wrap_angle(yw - prev_yw)) < 0.15:
                    is_distinct = False
                    break
            if is_distinct:
                seeds.append((sc, ccx, ccy, yw))
            if len(seeds) >= 4:
                break
        cap_fine = 0.02 * 0.02
        refined = []
        for _, init_cx, init_cy, init_yw in seeds:
            cur_cx = init_cx
            cur_cy = init_cy
            cur_yw = init_yw
            cur_sc = pose_score_center(cur_cx, cur_cy, cur_yw, xy_fine, model_fine, cap_fine)
            step_xy = 0.01
            step_yw = 0.05
            for round_idx in range(6):
                for pass_idx in range(3):
                    improved = False
                    for dx in (-step_xy, step_xy):
                        sc = pose_score_center(cur_cx + dx, cur_cy, cur_yw, xy_fine, model_fine, cap_fine)
                        if sc < cur_sc:
                            cur_sc = sc
                            cur_cx += dx
                            improved = True
                    for dy in (-step_xy, step_xy):
                        sc = pose_score_center(cur_cx, cur_cy + dy, cur_yw, xy_fine, model_fine, cap_fine)
                        if sc < cur_sc:
                            cur_sc = sc
                            cur_cy += dy
                            improved = True
                    for dyw in (-step_yw, step_yw):
                        sc = pose_score_center(cur_cx, cur_cy, cur_yw + dyw, xy_fine, model_fine, cap_fine)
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
        best_sc, best_cx, best_cy, best_yw = refined[0]
        cap_polish = 0.016 * 0.016
        best_sc = pose_score_center(best_cx, best_cy, best_yw, xy_fine, model_fine, cap_polish)
        step_xy = 0.002
        step_yw = 0.012
        for round_idx in range(5):
            improved = True
            tries = 0
            while improved and tries < 3:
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
                            sc = pose_score_center(base_cx + dx, base_cy + dy, base_yw + dyw, xy_fine, model_fine, cap_polish)
                            if sc < best_sc:
                                best_sc = sc
                                best_cx = base_cx + dx
                                best_cy = base_cy + dy
                                best_yw = base_yw + dyw
                                improved = True
            step_xy *= 0.5
            step_yw *= 0.5
        best_yw = wrap_angle(best_yw)
        tx, ty = origin_from_center(best_cx, best_cy, best_yw)
        return (np.array([tx, ty, tool_z], dtype=float), best_yw)
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        bpts = robot.color_points('blue')
        if bpts is not None:
            bp = np.asarray(bpts, dtype=float)
            if bp.ndim == 2 and bp.shape[1] >= 3 and (len(bp) >= 5):
                bp = bp[:, :3]
                bp = bp[np.all(np.isfinite(bp), axis=1)]
                if len(bp) >= 5:
                    med_b = np.median(bp, axis=0)
                    bp = bp[np.linalg.norm(bp[:, :2] - med_b[:2], axis=1) < 0.08]
                    if len(bp) >= 3:
                        zt = float(np.percentile(bp[:, 2], 90))
                        ctx['cube_xyz'] = np.array([float(np.median(bp[:, 0])), float(np.median(bp[:, 1])), zt - 0.02], dtype=float)
                        ctx['cube_yaw'] = 0.0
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
            ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
            oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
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