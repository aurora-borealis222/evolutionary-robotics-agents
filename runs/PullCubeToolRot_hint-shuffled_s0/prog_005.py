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

    best_score = 1e9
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
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
        ]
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
                        if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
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

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])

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
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.025


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    z_base = float(tool_xyz[2])

    robot.open()
    gx_candidates = (0.025, 0.035, 0.045)
    z_offsets = (0.002, 0.006, 0.010)
    yaw_offsets = (0.0, math.pi)

    for gx_local in gx_candidates:
        c = math.cos(tool_yaw)
        s = math.sin(tool_yaw)
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        z_hover = z_base + 0.122
        for grip_offset in yaw_offsets:
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            if not robot.move([gx, gy, z_hover], grip_yaw):
                continue
            for dz in z_offsets:
                z_grasp = z_base + dz
                if robot.move([gx, gy, z_grasp], grip_yaw):
                    robot.close()
                    robot.move([gx, gy, z_hover], grip_yaw)
                    ctx['z_grasp'] = z_grasp
                    ctx['grip_yaw_offset'] = grip_offset
                    ctx['grasp_x_local'] = gx_local
                    return

    gx_local = 0.04
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    z_grasp = z_base + 0.005
    robot.move([gx, gy, z_grasp], tool_yaw)
    robot.close()
    robot.move([gx, gy, z_grasp + 0.12], tool_yaw)
    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = 0.0
    ctx['grasp_x_local'] = gx_local


def try_hook_pose(robot, ctx, base_xy, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, hover_levels, hook_levels):
    rx_off = lx_c - gx_local
    ry_off = ly_c
    c = math.cos(phi)
    s = math.sin(phi)
    tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
    tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
    tcp_xy = np.array([tcp_x, tcp_y], dtype=float)
    if float(np.linalg.norm(tcp_xy - base_xy)) < 0.20:
        return False
    yaw_cmd = norm_angle(phi + grip_offset)
    for z_hover in hover_levels:
        if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
            for z_hook in hook_levels:
                if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                    ctx['hook_tcp_xy'] = tcp_xy
                    ctx['hook_phi'] = phi
                    ctx['hook_yaw_cmd'] = yaw_cmd
                    ctx['hook_z'] = z_hook
                    ctx['hook_lx_c'] = lx_c
                    ctx['hook_ly_c'] = ly_c
                    return True
            break
    return False


def compute_tcp_dist(base_xy, cube_xy, gx_local, lx_c, ly_c, phi):
    rx_off = lx_c - gx_local
    ry_off = ly_c
    c = math.cos(phi)
    s = math.sin(phi)
    tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
    tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
    dx = tcp_x - float(base_xy[0])
    dy = tcp_y - float(base_xy[1])
    return math.sqrt(dx * dx + dy * dy)


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.025))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))

    tier1_pockets = [
        (0.102, 0.067),
        (0.106, 0.065),
        (0.110, 0.064),
    ]
    tier1_deltas = (0.08, 0.0, 0.16, -0.08, 0.24)
    tier1_hovers = (z_grasp + 0.10, z_grasp + 0.075)
    tier1_hooks = (z_grasp + 0.008, z_grasp + 0.014)

    for lx_c, ly_c in tier1_pockets:
        for delta in tier1_deltas:
            phi = norm_angle(phi_radial + delta)
            if try_hook_pose(robot, ctx, base_xy, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, tier1_hovers, tier1_hooks):
                return True

    tier2_candidates = []
    tier2_pockets = [
        (0.106, 0.065),
        (0.112, 0.064),
        (0.116, 0.065),
    ]
    for lx_c, ly_c in tier2_pockets:
        rx_off = lx_c - gx_local
        delta_opt = -math.atan2(ly_c, rx_off)
        for off in (-0.24, -0.12, 0.0, 0.12, 0.24, 0.36):
            delta = delta_opt + off
            phi = norm_angle(phi_radial + delta)
            d_tcp = compute_tcp_dist(base_xy, cube_xy, gx_local, lx_c, ly_c, phi)
            tier2_candidates.append((d_tcp, lx_c, ly_c, phi))
    tier2_candidates.sort(key=lambda item: item[0])

    tier2_hovers = (z_grasp + 0.09, z_grasp + 0.068)
    tier2_hooks = (z_grasp + 0.008, z_grasp + 0.014, z_grasp + 0.018)
    for d_tcp, lx_c, ly_c, phi in tier2_candidates:
        if try_hook_pose(robot, ctx, base_xy, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, tier2_hovers, tier2_hooks):
            return True

    tier3_candidates = []
    tier3_pockets = [
        (0.118, 0.065),
        (0.121, 0.066),
        (0.123, 0.068),
    ]
    for lx_c, ly_c in tier3_pockets:
        rx_off = lx_c - gx_local
        delta_opt = -math.atan2(ly_c, rx_off)
        for off in (-0.25, -0.12, 0.0, 0.12, 0.25, 0.40):
            delta = delta_opt + off
            phi = norm_angle(phi_radial + delta)
            d_tcp = compute_tcp_dist(base_xy, cube_xy, gx_local, lx_c, ly_c, phi)
            tier3_candidates.append((d_tcp, lx_c, ly_c, phi))
    tier3_candidates.sort(key=lambda item: item[0])

    tier3_hovers = (z_grasp + 0.085, z_grasp + 0.062)
    tier3_hooks = (z_grasp + 0.010, z_grasp + 0.016, z_grasp + 0.005)
    for d_tcp, lx_c, ly_c, phi in tier3_candidates:
        if try_hook_pose(robot, ctx, base_xy, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, tier3_hovers, tier3_hooks):
            return True

    tier4_candidates = []
    for lx_c, ly_c in ((0.110, 0.065), (0.118, 0.068)):
        for delta in np.linspace(-1.4, 0.9, 17):
            phi = norm_angle(phi_radial + float(delta))
            d_tcp = compute_tcp_dist(base_xy, cube_xy, gx_local, lx_c, ly_c, phi)
            tier4_candidates.append((d_tcp, lx_c, ly_c, phi))
    tier4_candidates.sort(key=lambda item: item[0])

    for d_tcp, lx_c, ly_c, phi in tier4_candidates:
        if try_hook_pose(robot, ctx, base_xy, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, tier3_hovers, tier3_hooks):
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
    lx_c = float(ctx.get('hook_lx_c', 0.110))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_tool_neg_x = np.array([-c, -s], dtype=float)
    u_tool_pos_y = np.array([-s, c], dtype=float)
    u_loc_y = float(np.dot(u_radial, u_tool_pos_y))
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        alpha = 0.06
        u_pull = math.cos(alpha) * u_tool_neg_x + math.sin(alpha) * u_tool_pos_y

    cos_rad = float(np.dot(u_pull, u_radial))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.44
    if cos_rad >= 0.45:
        pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
        pull_dist = min(pull_dist, 0.58)
    else:
        pull_dist = min(0.22, max(0.0, dist - r_target) + gap)

    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.26:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            break

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    execute_pull(robot, ctx)
    for attempt in range(2):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) < 0.56:
            break
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = float(check[1])
        if not execute_hook(robot, ctx):
            break
        execute_pull(robot, ctx)