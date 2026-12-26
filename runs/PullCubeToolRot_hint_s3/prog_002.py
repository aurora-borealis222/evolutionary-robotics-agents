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


def cap_points_2d(xy, max_n):
    if len(xy) <= max_n:
        return xy
    idx = np.linspace(0, len(xy) - 1, max_n).astype(np.int64)
    return xy[idx]


def prune_isolated_2d(xy, radius):
    if len(xy) < 15:
        return xy
    if len(xy) > 600:
        return xy
    dx = xy[:, 0:1] - xy[np.newaxis, :, 0]
    dy = xy[:, 1:2] - xy[np.newaxis, :, 1]
    dsq = dx * dx + dy * dy
    cnt = np.sum(dsq <= radius * radius, axis=1)
    kept = xy[cnt >= 3]
    if len(kept) >= 10:
        return kept
    return xy


def filter_dense_cluster_2d(xy, cell, radius):
    if len(xy) < 20:
        return np.ones(len(xy), dtype=bool)
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    best_idx = int(np.argmax(cnt))
    best_pts = xy[inv == best_idx]
    center = np.median(best_pts, axis=0)
    dist = np.linalg.norm(xy - center[np.newaxis, :], axis=1)
    return dist <= radius


def select_tool_cluster_3d(pts):
    if len(pts) < 15:
        return pts
    cell = 0.03
    xy = pts[:, :2]
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    if len(uniq) > 800:
        mask = filter_dense_cluster_2d(xy, 0.05, 0.25)
        if int(np.sum(mask)) >= 12:
            return pts[mask]
        return pts

    cell_map = {}
    u_ix = (uniq // stride).astype(np.int64)
    u_iy = (uniq % stride).astype(np.int64)
    for idx in range(len(uniq)):
        cell_map[(int(u_ix[idx]), int(u_iy[idx]))] = idx

    visited = np.zeros(len(uniq), dtype=bool)
    comp_id = np.full(len(uniq), -1, dtype=np.int64)
    comp_counts = []
    cid = 0
    for start in range(len(uniq)):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        total = 0
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            comp_id[cur] = cid
            total += int(cnt[cur])
            cx = int(u_ix[cur])
            cy = int(u_iy[cur])
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if ox == 0 and oy == 0:
                        continue
                    nb = cell_map.get((cx + ox, cy + oy))
                    if nb is not None and not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
        comp_counts.append(total)
        cid += 1

    if len(comp_counts) == 1:
        return pts

    best_mask = None
    best_rank = -1.0
    for c_idx, c_cnt in enumerate(comp_counts):
        if c_cnt < 10:
            continue
        cell_mask = comp_id == c_idx
        pt_mask = cell_mask[inv]
        c_pts = pts[pt_mask]
        span_x = float(np.max(c_pts[:, 0]) - np.min(c_pts[:, 0]))
        span_y = float(np.max(c_pts[:, 1]) - np.min(c_pts[:, 1]))
        diag = math.hypot(span_x, span_y)
        z_med = float(np.median(c_pts[:, 2]))
        if diag > 0.42:
            rank = float(c_cnt) * 0.1
        elif 0.14 <= diag <= 0.34 and -0.02 <= z_med <= 0.09:
            rank = float(c_cnt) * 2.0
        elif -0.02 <= z_med <= 0.09:
            rank = float(c_cnt) * 1.2
        else:
            rank = float(c_cnt) * 0.3
        if rank > best_rank:
            best_rank = rank
            best_mask = pt_mask

    if best_mask is not None and int(np.sum(best_mask)) >= 10:
        return pts[best_mask]
    return pts


def smooth_mode_1d(vals, bin_w, win_bins):
    v_lo = float(np.min(vals))
    v_hi = float(np.max(vals))
    if v_hi - v_lo < bin_w:
        return float(np.median(vals))
    n_bins = max(3, min(80, int(math.ceil((v_hi - v_lo) / bin_w))))
    hist, edges = np.histogram(vals, bins=n_bins, range=(v_lo, v_hi))
    if n_bins <= win_bins:
        return float(np.median(vals))
    kernel = np.ones(win_bins, dtype=float)
    smoothed = np.convolve(hist.astype(float), kernel, mode='valid')
    best_i = int(np.argmax(smoothed))
    left_edge = float(edges[best_i])
    right_edge = float(edges[best_i + win_bins])
    return 0.5 * (left_edge + right_edge)


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap_sq, w_out):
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


def score_l_pose_cauchy(tx, ty, yaw, xy_ds, model_xy, sigma_sq, w_out):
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
    lo = float(np.mean(np.log1p(d_out_sq / sigma_sq)))
    lm = float(np.mean(np.log1p(d_m2p_sq / sigma_sq)))
    return w_out * lo + lm


def origin_from_center(cx, cy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (c * 0.1204545 - s * 0.0170455)
    ty = cy - (s * 0.1204545 + c * 0.0170455)
    return tx, ty


def center_from_origin(tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    cx = tx + (c * 0.1204545 - s * 0.0170455)
    cy = ty + (s * 0.1204545 + c * 0.0170455)
    return cx, cy


def refine_pose_centered(tx, ty, yaw, xy_ds, model_xy, param, w_out, step_xy, step_yaw, n_rounds, yaw_limit, use_cauchy):
    best_cx, best_cy = center_from_origin(tx, ty, yaw)
    best_yaw = yaw
    btx, bty = origin_from_center(best_cx, best_cy, best_yaw)
    if use_cauchy:
        best_score = score_l_pose_cauchy(btx, bty, best_yaw, xy_ds, model_xy, param, w_out)
    else:
        best_score = score_l_pose(btx, bty, best_yaw, xy_ds, model_xy, param, w_out)

    dirs = (
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    )
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 6:
            improved = False
            tries += 1
            cur_cx = best_cx
            cur_cy = best_cy
            cur_yaw = best_yaw
            for dx_s, dy_s, dw_s in dirs:
                ncx = cur_cx + dx_s * step_xy
                ncy = cur_cy + dy_s * step_xy
                nyaw = norm_angle(cur_yaw + dw_s * step_yaw)
                if yaw_limit is not None and abs(nyaw) > yaw_limit:
                    continue
                ntx, nty = origin_from_center(ncx, ncy, nyaw)
                if use_cauchy:
                    sc = score_l_pose_cauchy(ntx, nty, nyaw, xy_ds, model_xy, param, w_out)
                else:
                    sc = score_l_pose(ntx, nty, nyaw, xy_ds, model_xy, param, w_out)
                if sc < best_score:
                    best_score = sc
                    best_cx = ncx
                    best_cy = ncy
                    best_yaw = nyaw
                    improved = True
        step_xy *= 0.5
        step_yaw *= 0.5

    ftx, fty = origin_from_center(best_cx, best_cy, best_yaw)
    return best_score, ftx, fty, best_yaw


def search_yaw_candidates(yaw_list, xy_coarse, model_coarse, cap_coarse, w_out):
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    all_cands = []
    for yaw in yaw_list:
        yw = norm_angle(float(yaw))
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo1 = float(np.percentile(rx, 1))
        x_hi1 = float(np.percentile(rx, 99))
        y_lo1 = float(np.percentile(ry, 1))
        y_hi1 = float(np.percentile(ry, 99))
        x_lo2 = float(np.percentile(rx, 4))
        x_hi2 = float(np.percentile(rx, 96))
        y_lo2 = float(np.percentile(ry, 4))
        y_hi2 = float(np.percentile(ry, 96))
        rx_mode = smooth_mode_1d(rx, 0.01, 5)
        ry_mode = smooth_mode_1d(ry, 0.01, 5)
        loc_candidates = (
            (0.5 * (x_lo1 + x_hi1) - 0.1, 0.5 * (y_lo1 + y_hi1) - 0.0375),
            (0.5 * (x_lo2 + x_hi2) - 0.1, 0.5 * (y_lo2 + y_hi2) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.1204545, -s * cx_mean + c * cy_mean - 0.0170455),
            (x_hi1 - 0.2, y_hi1 - 0.1),
            (x_hi1 - 0.2, y_lo1 + 0.025),
            (x_lo1, y_lo1 + 0.025),
            (rx_mode - 0.175, ry_mode),
            (x_lo1, ry_mode),
            (x_hi1 - 0.2, ry_mode),
        )
        best_yw_sc = 1e9
        best_yw_tx = 0.0
        best_yw_ty = 0.0
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_coarse, w_out)
            if sc < best_yw_sc:
                best_yw_sc = sc
                best_yw_tx = tx
                best_yw_ty = ty
        all_cands.append((best_yw_sc, best_yw_tx, best_yw_ty, yw))

    all_cands.sort(key=lambda item: item[0])
    seeds = []
    for item in all_cands:
        if len(seeds) == 0:
            seeds.append(item)
            continue
        is_distinct = True
        for prev in seeds:
            if abs(norm_angle(item[3] - prev[3])) < 0.09 and math.hypot(item[1] - prev[1], item[2] - prev[2]) < 0.022:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)
        if len(seeds) >= 6:
            break
    return seeds


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None

    pts = select_tool_cluster_3d(pts)
    if len(pts) < 10:
        return None

    table_pts = pts[(pts[:, 2] >= -0.02) & (pts[:, 2] <= 0.10)]
    if len(table_pts) >= 15:
        pts = table_pts
    else:
        med_z = float(np.median(pts[:, 2]))
        z_kept = pts[np.abs(pts[:, 2] - med_z) < 0.08]
        if len(z_kept) >= 10:
            pts = z_kept

    z_vals = pts[:, 2]
    z_lo = float(np.min(z_vals))
    z_hi = float(np.max(z_vals))
    if z_hi - z_lo < 0.004:
        z_top_mode = float(np.median(z_vals))
    else:
        n_bins = max(1, min(60, int(math.ceil((z_hi - z_lo) / 0.004))))
        hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi))
        peak = int(np.max(hist))
        thresh = max(5, int(0.18 * peak))
        top_bin = int(np.argmax(hist))
        for b_idx in range(n_bins - 1, -1, -1):
            if int(hist[b_idx]) >= thresh:
                top_bin = b_idx
                break
        z_top_mode = 0.5 * float(edges[top_bin] + edges[top_bin + 1])

    top_pts = pts[(z_vals >= z_top_mode - 0.008) & (z_vals <= z_top_mode + 0.010)]
    if len(top_pts) >= 15:
        tool_z = float(np.median(top_pts[:, 2]) - 0.025)
        if tool_z < 0.012 or tool_z > 0.038:
            tool_z = 0.025
    else:
        tool_z = 0.025

    prism_pts = pts[(z_vals >= z_top_mode - 0.052) & (z_vals <= z_top_mode + 0.012)]
    base_pts = prism_pts if len(prism_pts) >= 15 else pts

    xy_prism = base_pts[:, :2]
    xy_top = top_pts[:, :2] if len(top_pts) >= 20 else np.zeros((0, 2), dtype=float)

    prism_vox_fine = prune_isolated_2d(voxel_downsample_2d(xy_prism, 0.007), 0.020)
    top_vox_fine = prune_isolated_2d(voxel_downsample_2d(xy_top, 0.007), 0.020) if len(xy_top) >= 20 else np.zeros((0, 2), dtype=float)

    top_is_complete = False
    if len(top_vox_fine) >= 25 and len(prism_vox_fine) > 0:
        if len(top_vox_fine) >= 0.85 * len(prism_vox_fine):
            tx_span = float(np.max(top_vox_fine[:, 0]) - np.min(top_vox_fine[:, 0]))
            ty_span = float(np.max(top_vox_fine[:, 1]) - np.min(top_vox_fine[:, 1]))
            if math.hypot(tx_span, ty_span) >= 0.16:
                top_is_complete = True

    xy_use = xy_top if top_is_complete else xy_prism
    xy_coarse = voxel_downsample_2d(xy_use, 0.014)
    xy_coarse = prune_isolated_2d(xy_coarse, 0.032)
    xy_coarse = cap_points_2d(xy_coarse, 140)

    xy_fine = top_vox_fine if top_is_complete else prism_vox_fine
    xy_fine = cap_points_2d(xy_fine, 260)

    if len(xy_coarse) < 8 or len(xy_fine) < 8:
        xy_coarse = cap_points_2d(voxel_downsample_2d(pts[:, :2], 0.014), 140)
        xy_fine = cap_points_2d(voxel_downsample_2d(pts[:, :2], 0.007), 260)
    if len(xy_coarse) < 8 or len(xy_fine) < 8:
        return None

    model_coarse = make_l_model(10, 3, 3, 8)
    model_fine = make_l_model(16, 5, 5, 12)

    cap_coarse = 0.036 * 0.036
    cap_fine = 0.024 * 0.024
    cap_tight = 0.012 * 0.012

    in_range_yaws = np.linspace(-1.18, 1.18, 95)
    seeds_in = search_yaw_candidates(in_range_yaws, xy_coarse, model_coarse, cap_coarse, 1.5)

    best_score = 1e9
    best_tx = seeds_in[0][1]
    best_ty = seeds_in[0][2]
    best_yaw = seeds_in[0][3]
    for sc0, tx0, ty0, yw0 in seeds_in:
        sc, tx, ty, yw = refine_pose_centered(
            tx0, ty0, yw0, xy_fine, model_fine, cap_fine, 1.4, 0.008, 0.032, 5, 1.28, False
        )
        if sc < best_score:
            best_score = sc
            best_tx = tx
            best_ty = ty
            best_yaw = yw

    out_left = np.linspace(-math.pi, -1.20, 44, endpoint=False)
    out_right = np.linspace(1.20, math.pi, 44, endpoint=False)
    out_yaws = np.concatenate((out_left, out_right))
    seeds_out = search_yaw_candidates(out_yaws, xy_coarse, model_coarse, cap_coarse, 1.5)
    best_out_score = 1e9
    best_out_tx = best_tx
    best_out_ty = best_ty
    best_out_yaw = best_yaw
    for sc0, tx0, ty0, yw0 in seeds_out[:3]:
        sc, tx, ty, yw = refine_pose_centered(
            tx0, ty0, yw0, xy_fine, model_fine, cap_fine, 1.4, 0.008, 0.032, 5, None, False
        )
        if sc < best_out_score:
            best_out_score = sc
            best_out_tx = tx
            best_out_ty = ty
            best_out_yaw = yw

    yaw_limit = 1.28
    if best_out_score < 0.65 * best_score:
        best_score = best_out_score
        best_tx = best_out_tx
        best_ty = best_out_ty
        best_yaw = best_out_yaw
        yaw_limit = None

    sc_t, best_tx, best_ty, best_yaw = refine_pose_centered(
        best_tx, best_ty, best_yaw, xy_fine, model_fine, cap_tight, 1.1, 0.004, 0.015, 5, yaw_limit, False
    )

    sigma_sq = 0.008 * 0.008
    sc_c, best_tx, best_ty, best_yaw = refine_pose_centered(
        best_tx, best_ty, best_yaw, xy_fine, model_fine, sigma_sq, 1.2, 0.003, 0.012, 4, yaw_limit, True
    )

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        c_xyz = np.asarray(cube_res[0], dtype=float)
        if c_xyz.shape[0] >= 3 and np.all(np.isfinite(c_xyz[:3])):
            ctx['cube_xyz'] = c_xyz[:3].copy()
            ctx['cube_yaw'] = float(cube_res[1])
    if 'cube_xyz' not in ctx:
        blue_pts = robot.color_points('blue')
        if blue_pts is not None:
            bpts = np.asarray(blue_pts, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) >= 3:
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                if len(bpts) >= 3:
                    bz = float(np.percentile(bpts[:, 2], 85)) - 0.02
                    ctx['cube_xyz'] = np.array(
                        [float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), max(0.02, bz)],
                        dtype=float,
                    )
                    ctx['cube_yaw'] = 0.0

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            if r_yaw > math.pi * 0.5:
                r_yaw -= math.pi
            elif r_yaw < -math.pi * 0.5:
                r_yaw += math.pi
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
            oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

    if tool_xyz is not None and tool_yaw is not None:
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
    if 'cube_xyz' not in ctx:
        return False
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