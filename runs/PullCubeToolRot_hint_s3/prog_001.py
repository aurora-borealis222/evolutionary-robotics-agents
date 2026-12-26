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


def prune_isolated_2d(xy, radius):
    if len(xy) < 15:
        return xy
    dx = xy[:, 0:1] - xy[np.newaxis, :, 0]
    dy = xy[:, 1:2] - xy[np.newaxis, :, 1]
    dsq = dx * dx + dy * dy
    cnt = np.sum(dsq <= radius * radius, axis=1)
    kept = xy[cnt >= 3]
    if len(kept) >= 12:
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


def refine_pose(tx, ty, yaw, xy_ds, model_xy, cap_sq, w_out, step_xy, step_yaw, n_rounds):
    best_tx = tx
    best_ty = ty
    best_yaw = yaw
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_sq, w_out)
    dirs = (
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    )
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 5:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx_s, dy_s, dw_s in dirs:
                ntx = cur_tx + dx_s * step_xy
                nty = cur_ty + dy_s * step_xy
                nyaw = cur_yaw + dw_s * step_yaw
                if abs(nyaw) > 1.25:
                    continue
                sc = score_l_pose(ntx, nty, nyaw, xy_ds, model_xy, cap_sq, w_out)
                if sc < best_score:
                    best_score = sc
                    best_tx = ntx
                    best_ty = nty
                    best_yaw = nyaw
                    improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_score, best_tx, best_ty, best_yaw


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None

    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.40]
    if len(pts) < 10:
        return None

    mask_cluster = filter_dense_cluster_2d(pts[:, :2], 0.05, 0.25)
    if int(np.sum(mask_cluster)) >= 12:
        pts = pts[mask_cluster]

    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.08]
    if len(pts) < 10:
        return None

    z_vals = pts[:, 2]
    z_lo = float(np.min(z_vals))
    z_hi = float(np.max(z_vals))
    if z_hi - z_lo < 0.004:
        z_top_mode = float(np.median(z_vals))
    else:
        n_bins = max(1, min(60, int(math.ceil((z_hi - z_lo) / 0.004))))
        hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi))
        peak = int(np.max(hist))
        thresh = max(6, int(0.2 * peak))
        top_bin = int(np.argmax(hist))
        for b_idx in range(n_bins - 1, -1, -1):
            if int(hist[b_idx]) >= thresh:
                top_bin = b_idx
                break
        z_top_mode = 0.5 * float(edges[top_bin] + edges[top_bin + 1])

    top_pts = pts[(z_vals >= z_top_mode - 0.008) & (z_vals <= z_top_mode + 0.010)]
    if len(top_pts) >= 15:
        tool_z = float(np.median(top_pts[:, 2]) - 0.025)
    else:
        tool_z = 0.025

    use_top = False
    if len(top_pts) >= 20:
        tx_span = float(np.max(top_pts[:, 0]) - np.min(top_pts[:, 0]))
        ty_span = float(np.max(top_pts[:, 1]) - np.min(top_pts[:, 1]))
        if math.hypot(tx_span, ty_span) >= 0.16:
            use_top = True

    if use_top:
        xy = top_pts[:, :2]
    else:
        prism_pts = pts[(z_vals >= z_top_mode - 0.048) & (z_vals <= z_top_mode + 0.010)]
        xy = prism_pts[:, :2] if len(prism_pts) >= 15 else pts[:, :2]

    xy_coarse = voxel_downsample_2d(xy, 0.012)
    xy_coarse = prune_isolated_2d(xy_coarse, 0.028)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    xy_fine = prune_isolated_2d(xy_fine, 0.018)
    if len(xy_coarse) < 8 or len(xy_fine) < 8:
        return None

    model_coarse = make_l_model(11, 4, 4, 9)
    model_fine = make_l_model(17, 5, 5, 13)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    cap_coarse = 0.035 * 0.035
    cap_fine = 0.025 * 0.025
    cap_tight = 0.014 * 0.014

    all_cands = []
    for yaw in np.linspace(-1.15, 1.15, 77):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo1 = float(np.percentile(rx, 1))
        x_hi1 = float(np.percentile(rx, 99))
        y_lo1 = float(np.percentile(ry, 1))
        y_hi1 = float(np.percentile(ry, 99))
        x_lo2 = float(np.percentile(rx, 3))
        x_hi2 = float(np.percentile(rx, 97))
        y_lo2 = float(np.percentile(ry, 3))
        y_hi2 = float(np.percentile(ry, 97))
        loc_candidates = (
            (0.5 * (x_lo1 + x_hi1) - 0.1, 0.5 * (y_lo1 + y_hi1) - 0.0375),
            (0.5 * (x_lo2 + x_hi2) - 0.1, 0.5 * (y_lo2 + y_hi2) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
            (x_hi1 - 0.2, y_hi1 - 0.1),
            (x_hi1 - 0.2, y_lo1 + 0.025),
            (x_lo1, y_lo1 + 0.025),
        )
        best_yw_sc = 1e9
        best_yw_tx = 0.0
        best_yw_ty = 0.0
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_coarse, 1.4)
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
            if abs(item[3] - prev[3]) < 0.08 and math.hypot(item[1] - prev[1], item[2] - prev[2]) < 0.02:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)
        if len(seeds) >= 6:
            break

    best_score = 1e9
    best_tx = seeds[0][1]
    best_ty = seeds[0][2]
    best_yaw = seeds[0][3]
    for sc0, tx0, ty0, yw0 in seeds:
        sc, tx, ty, yw = refine_pose(
            tx0, ty0, yw0, xy_fine, model_fine, cap_fine, 1.3, 0.008, 0.035, 5
        )
        if sc < best_score:
            best_score = sc
            best_tx = tx
            best_ty = ty
            best_yaw = yw

    sc_t, best_tx, best_ty, best_yaw = refine_pose(
        best_tx, best_ty, best_yaw, xy_fine, model_fine, cap_tight, 1.0, 0.004, 0.015, 5
    )

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        blue_pts = robot.color_points('blue')
        if blue_pts is not None:
            bpts = np.asarray(blue_pts, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) >= 5:
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                if len(bpts) >= 5:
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