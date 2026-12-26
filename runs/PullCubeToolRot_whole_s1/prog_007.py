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
    top_tight = pts[pts[:, 2] >= z_top - 0.010]
    if len(top_tight) >= 30:
        use_pts = top_tight
    else:
        top_pts = pts[pts[:, 2] >= z_top - 0.015]
        if len(top_pts) >= 20:
            use_pts = top_pts
        else:
            use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    tool_z = max(0.020, min(0.030, tool_z))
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

    for yaw in np.linspace(-1.31, 1.31, 61):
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
    step_yaw = 0.045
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
    ctx['grasp_x_local'] = 0.03


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    z_grasp = max(0.022, min(0.032, float(tool_xyz[2]) + 0.002))
    z_hover = z_grasp + 0.12
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)

    robot.open()
    gx_candidates = [0.03, 0.04, 0.055, 0.075]
    grip_offsets = [0.0, math.pi]

    chosen_gx = 0.03
    chosen_offset = 0.0
    chosen_z = z_grasp
    chosen_x = float(tool_xyz[0]) + c * chosen_gx
    chosen_y = float(tool_xyz[1]) + s * chosen_gx
    grasped = False

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for offset in grip_offsets:
            grip_yaw = norm_angle(tool_yaw + offset)
            hover_ok = False
            for zh in (z_hover, z_grasp + 0.09):
                if robot.move([gx, gy, zh], grip_yaw):
                    hover_ok = True
                    break
            if not hover_ok:
                continue
            for zg in (z_grasp, z_grasp + 0.004):
                if robot.move([gx, gy, zg], grip_yaw):
                    chosen_gx = gx_local
                    chosen_offset = offset
                    chosen_z = zg
                    chosen_x = gx
                    chosen_y = gy
                    grasped = True
                    break
            if grasped:
                break
        if grasped:
            break

    robot.close()
    lift_yaw = norm_angle(tool_yaw + chosen_offset)
    if not robot.move([chosen_x, chosen_y, z_hover], lift_yaw):
        robot.move([chosen_x, chosen_y, z_grasp + 0.09], lift_yaw)

    ctx['z_grasp'] = chosen_z
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx


def cube_half_extent(phi, cube_yaw):
    ang = phi - cube_yaw
    return 0.02 * (abs(math.cos(ang)) + abs(math.sin(ang)))


def execute_hook(robot, ctx, z_lift=0.006, skip_phis=None):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    gx_local = float(ctx.get('grasp_x_local', 0.03))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + z_lift
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075, z_grasp + 0.058]

    candidates = []
    tier1_pockets = [(0.106, 0.0625), (0.112, 0.0625)]
    tier1_deltas = [0.12, 0.08, 0.18, 0.04, 0.24]
    for lx_c, ly_c in tier1_pockets:
        for d in tier1_deltas:
            candidates.append((lx_c, ly_c, d))

    tier2_pockets = [(0.116, 0.0625), (0.120, 0.0625)]
    tier2_deltas = [0.10, 0.0, 0.18, -0.08, 0.26, -0.16]
    for lx_c, ly_c in tier2_pockets:
        for d in tier2_deltas:
            candidates.append((lx_c, ly_c, d))

    tier3_pockets = [(0.122, 0.0625), (0.126, 0.0625)]
    tier3_deltas = [0.0, -0.10, -0.20, -0.30, 0.08, -0.40, 0.18, 0.30]
    for lx_c, ly_c in tier3_pockets:
        for d in tier3_deltas:
            candidates.append((lx_c, ly_c, d))

    tier4_pockets = [(0.116, 0.057), (0.116, 0.068), (0.122, 0.057), (0.122, 0.068)]
    tier4_deltas = [0.08, 0.0, -0.12, -0.24, 0.18]
    for lx_c, ly_c in tier4_pockets:
        for d in tier4_deltas:
            candidates.append((lx_c, ly_c, d))

    for lx_c, ly_c, delta in candidates:
        phi = norm_angle(phi_radial + delta)
        if skip_phis is not None:
            too_close = False
            for sp in skip_phis:
                if abs(norm_angle(phi - sp)) < 0.03:
                    too_close = True
                    break
            if too_close:
                continue

        hw = cube_half_extent(phi, cube_yaw)
        if lx_c + hw > 0.148:
            continue
        if ly_c - hw < 0.027 or ly_c + hw > 0.098:
            continue

        rx_off = lx_c - gx_local
        ry_off = ly_c
        yaw_cmd = norm_angle(phi + grip_offset)
        c = math.cos(phi)
        s = math.sin(phi)
        tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
        tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)

        for z_hover in hover_levels:
            if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                for zh_try in (z_hook, z_hook + 0.005):
                    if robot.move([tcp_x, tcp_y, zh_try], yaw_cmd):
                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['hook_phi'] = phi
                        ctx['hook_yaw_cmd'] = yaw_cmd
                        ctx['hook_z'] = zh_try
                        ctx['hook_lx_c'] = lx_c
                        return True
                break
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx, z_lift=0.006, skip_phis=None)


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
    gap = max(0.0, (0.15 - lx_c) - 0.02) + 0.02
    r_target = 0.42
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.60)

    step_len = 0.03
    traveled = 0.0
    last_xy = tcp_start.copy()
    while traveled < pull_dist - 1e-4:
        next_t = min(pull_dist, traveled + step_len)
        p_xy = tcp_start + u_pull * next_t
        if float(np.linalg.norm(p_xy - base_xy)) < 0.26:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
            traveled = next_t
        else:
            half_t = traveled + 0.5 * (next_t - traveled)
            if half_t - traveled > 0.008:
                p_half = tcp_start + u_pull * half_t
                if float(np.linalg.norm(p_half - base_xy)) >= 0.26:
                    if robot.move([float(p_half[0]), float(p_half[1]), z_hook], yaw_cmd):
                        last_xy = p_half
                        traveled = half_t
                        continue
            break

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    prev_cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    used_phis = [float(ctx['hook_phi'])]

    execute_pull(robot, ctx)

    for attempt in range(2):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist < 0.56:
            ctx['cube_xyz'] = new_cube
            ctx['cube_yaw'] = float(check[1])
            break
        moved = float(np.linalg.norm(new_cube[:2] - prev_cube_xy))
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = float(check[1])
        prev_cube_xy = new_cube[:2].copy()
        z_lift = 0.003 if moved < 0.03 else 0.006
        skip = used_phis if moved < 0.03 else None
        if execute_hook(robot, ctx, z_lift=z_lift, skip_phis=skip):
            used_phis.append(float(ctx['hook_phi']))
            execute_pull(robot, ctx)
        elif execute_hook(robot, ctx, z_lift=0.006, skip_phis=None):
            used_phis.append(float(ctx['hook_phi']))
            execute_pull(robot, ctx)
        else:
            break