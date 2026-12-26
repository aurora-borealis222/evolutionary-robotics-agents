def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h, inset=0.0025):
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


def extract_top_plane_pts(pts):
    z = pts[:, 2]
    med_z = float(np.median(z))
    pts = pts[np.abs(z - med_z) < 0.08]
    if len(pts) < 10:
        return None, 0.025
    z = pts[:, 2]
    z_lo = float(np.percentile(z, 2))
    z_hi = float(np.percentile(z, 98))
    if z_hi - z_lo < 0.008 or len(pts) < 40:
        z_top = float(np.percentile(z, 90))
        top_pts = pts[z >= z_top - 0.015]
        use_pts = top_pts if len(top_pts) >= 15 else pts
        tool_z = float(np.median(use_pts[:, 2]) - 0.025)
        return use_pts, tool_z

    n_bins = max(4, int(math.ceil((z_hi - z_lo) / 0.004)))
    hist, edges = np.histogram(z, bins=n_bins, range=(z_lo, z_hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    max_cnt = float(np.max(hist))
    z_thresh = float(np.percentile(z, 75)) - 0.015
    valid = np.where((centers >= z_thresh) & (hist >= 0.2 * max_cnt))[0]
    if len(valid) > 0:
        upper_peak = valid[-1]
        z_peak = float(centers[upper_peak])
    else:
        z_peak = float(centers[int(np.argmax(hist))])

    near_peak = pts[np.abs(z - z_peak) <= 0.007]
    if len(near_peak) >= 20:
        z_plane = float(np.median(near_peak[:, 2]))
        tight = pts[np.abs(z - z_plane) <= 0.008]
        if len(tight) >= 20:
            return tight, z_plane - 0.025
        return near_peak, z_plane - 0.025

    z_top = float(np.percentile(z, 92))
    top_pts = pts[z >= z_top - 0.012]
    if len(top_pts) >= 20:
        return top_pts, float(np.median(top_pts[:, 2]) - 0.025)
    return pts, float(np.percentile(z, 90) - 0.025)


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.20), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.20), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.10), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap):
    if len(xy_ds) == 0:
        return 1e9
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def refine_l_pose(tx, ty, yaw, xy_ds, model_xy, cap, step_xy, step_yaw, n_rounds, max_tries, full_grid):
    best_tx = tx
    best_ty = ty
    best_yaw = yaw
    best_sc = score_l_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap)
    if full_grid:
        moves = []
        for dx in (-1.0, 0.0, 1.0):
            for dy in (-1.0, 0.0, 1.0):
                for dyaw in (-1.0, 0.0, 1.0):
                    if dx != 0.0 or dy != 0.0 or dyaw != 0.0:
                        moves.append((dx, dy, dyaw))
    else:
        moves = [
            (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
            (1.0, 0.0, 1.0), (-1.0, 0.0, -1.0),
            (0.0, 1.0, 1.0), (0.0, -1.0, -1.0),
        ]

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
                sc = score_l_pose(ntx, nty, nyaw, xy_ds, model_xy, cap)
                if sc < best_sc:
                    best_sc = sc
                    best_tx = ntx
                    best_ty = nty
                    best_yaw = nyaw
                    improved = True
        cur_sxy *= 0.5
        cur_syaw *= 0.5
    return best_sc, best_tx, best_ty, norm_angle(best_yaw)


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

    use_pts, tool_z = extract_top_plane_pts(pts)
    if use_pts is None or len(use_pts) < 10:
        return None

    med2 = np.median(use_pts[:, :2], axis=0)
    r2 = np.linalg.norm(use_pts[:, :2] - med2, axis=1)
    use_pts = use_pts[r2 < 0.25]
    if len(use_pts) < 10:
        return None

    xy = use_pts[:, :2]
    xy_coarse = remove_isolated_2d(voxel_downsample_2d(xy, 0.009), 0.028, 2)
    xy_fine = remove_isolated_2d(voxel_downsample_2d(xy, 0.005), 0.022, 2)
    if len(xy_coarse) < 6 or len(xy_fine) < 8:
        return None

    model_coarse = make_l_model(12, 4, 4, 10, inset=0.004)
    model_med = make_l_model(17, 5, 5, 14, inset=0.003)
    model_fine = make_l_model(21, 7, 7, 18, inset=0.0025)

    cx_mean = float(np.median(xy_coarse[:, 0]))
    cy_mean = float(np.median(xy_coarse[:, 1]))
    cx_avg = float(np.mean(xy_coarse[:, 0]))
    cy_avg = float(np.mean(xy_coarse[:, 1]))

    yaw_list = list(np.linspace(-math.pi, math.pi, 73)[:-1])
    if seed_yaw is not None:
        yaw_list.append(norm_angle(seed_yaw))
        yaw_list.append(norm_angle(seed_yaw + math.pi))

    cap_coarse = 0.04 * 0.04
    candidates = []
    for yw_val in yaw_list:
        yw = float(yw_val)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 2))
        x_hi = float(np.percentile(rx, 98))
        y_lo = float(np.percentile(ry, 2))
        y_hi = float(np.percentile(ry, 98))
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.10, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_avg + s * cy_avg - 0.1204545, -s * cx_avg + c * cy_avg - 0.0170455),
            (c * cx_mean + s * cy_mean - 0.1204545, -s * cx_mean + c * cy_mean - 0.0170455),
            (x_hi - 0.20, y_hi - 0.10),
            (x_lo, y_lo + 0.025),
            (x_hi - 0.20, y_lo + 0.025),
            (x_lo, y_hi - 0.10),
        ]
        best_for_yaw = None
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_coarse)
            if best_for_yaw is None or sc < best_for_yaw[0]:
                best_for_yaw = (sc, tx, ty, yw)
        if best_for_yaw is not None:
            candidates.append(best_for_yaw)

    if len(candidates) == 0:
        return None
    candidates.sort(key=lambda item: item[0])

    seeds = []
    for item in candidates:
        sc, tx, ty, yw = item
        far = True
        for prev in seeds:
            dyaw = abs(norm_angle(yw - prev[3]))
            dxy = math.hypot(tx - prev[1], ty - prev[2])
            if dyaw < 0.18 and dxy < 0.025:
                far = False
                break
        if far:
            seeds.append(item)
            if len(seeds) >= 6:
                break

    med_refined = []
    for sc0, tx0, ty0, yw0 in seeds:
        r = refine_l_pose(tx0, ty0, yw0, xy_fine, model_med, 0.03 * 0.03, 0.008, 0.05, 4, 3, False)
        med_refined.append(r)
    med_refined.sort(key=lambda item: item[0])

    best_final = None
    for sc1, tx1, ty1, yw1 in med_refined[:2]:
        r1 = refine_l_pose(tx1, ty1, yw1, xy_fine, model_fine, 0.025 * 0.025, 0.004, 0.025, 5, 4, True)
        r2 = refine_l_pose(r1[1], r1[2], r1[3], xy_fine, model_fine, 0.015 * 0.015, 0.001, 0.008, 4, 3, True)
        if best_final is None or r2[0] < best_final[0]:
            best_final = r2

    return np.array([best_final[1], best_final[2], tool_z], dtype=float), norm_angle(best_final[3])


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        bpts = robot.color_points('blue')
        if bpts is not None:
            bp = np.asarray(bpts, dtype=float)
            if bp.ndim == 2 and bp.shape[1] >= 3 and len(bp) > 0:
                fin = np.all(np.isfinite(bp[:, :3]), axis=1)
                bp = bp[fin, :3]
                if len(bp) > 0:
                    ctx['cube_xyz'] = np.median(bp, axis=0).astype(float)
                    ctx['cube_yaw'] = 0.0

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