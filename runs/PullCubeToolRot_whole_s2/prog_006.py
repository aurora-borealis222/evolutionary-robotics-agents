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


def refine_l_pose(tx0, ty0, yaw0, xy_fine, model_fine):
    best_tx = tx0
    best_ty = ty0
    best_yaw = yaw0
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    step_xy = 0.008
    step_yaw = 0.05
    for round_idx in range(8):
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
    return best_score, best_tx, best_ty, norm_angle(best_yaw)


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
    xy_coarse = voxel_downsample_2d(xy, 0.010)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    model_coarse = make_l_model(13, 4, 4, 10)
    model_fine = make_l_model(19, 6, 6, 15)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    coarse_list = []
    for yaw in np.linspace(-1.31, 1.31, 53):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 2))
        x_hi = float(np.percentile(rx, 98))
        y_lo = float(np.percentile(ry, 2))
        y_hi = float(np.percentile(ry, 98))
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
            (x_hi - 0.2, y_lo + 0.025),
        ]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            coarse_list.append((sc, tx, ty, yw))

    coarse_list.sort(key=lambda item: item[0])
    seeds = []
    for sc, tx, ty, yw in coarse_list:
        far_enough = True
        for stx, sty, syw in seeds:
            if abs(norm_angle(yw - syw)) < 0.18 and math.hypot(tx - stx, ty - sty) < 0.025:
                far_enough = False
                break
        if far_enough:
            seeds.append((tx, ty, yw))
            if len(seeds) >= 3:
                break

    if not seeds:
        return None

    best_score = 1e9
    best_tx = seeds[0][0]
    best_ty = seeds[0][1]
    best_yaw = seeds[0][2]
    for stx, sty, syw in seeds:
        sc, rtx, rty, ryw = refine_l_pose(stx, sty, syw, xy_fine, model_fine)
        if sc < best_score:
            best_score = sc
            best_tx = rtx
            best_ty = rty
            best_yaw = ryw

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
    ctx['grasp_x_local'] = 0.028


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    z_base = float(tool_xyz[2]) + 0.002
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)

    gx_candidates = [0.028, 0.04, 0.055, 0.075, 0.095, 0.115]
    grasp_z_candidates = [z_base, z_base + 0.005, z_base + 0.010]
    offset_candidates = [0.0, math.pi]

    robot.open()
    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in offset_candidates:
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            z_hover = z_base + 0.12
            if not robot.move([gx, gy, z_hover], grip_yaw):
                z_hover = z_base + 0.09
                if not robot.move([gx, gy, z_hover], grip_yaw):
                    continue
            reached_z = None
            for z_try in grasp_z_candidates:
                if robot.move([gx, gy, z_try], grip_yaw):
                    reached_z = z_try
                    break
            if reached_z is None:
                continue
            robot.close()
            if not robot.move([gx, gy, z_base + 0.12], grip_yaw):
                if not robot.move([gx, gy, z_base + 0.09], grip_yaw):
                    robot.move([gx, gy, z_base + 0.075], grip_yaw)
            ctx['z_grasp'] = reached_z
            ctx['grip_yaw_offset'] = grip_offset
            ctx['grasp_x_local'] = gx_local
            return True
    return False


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.028))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075, z_grasp + 0.058]
    hook_z_levels = [z_grasp + 0.008, z_grasp + 0.012]
    delta_candidates = [
        0.06, 0.0, 0.12,
        -0.12, -0.24, -0.36, -0.48, -0.60, -0.72, -0.84,
        0.20, 0.32, -0.96, 0.44,
    ]
    pocket_candidates = [
        (0.106, 0.0625),
        (0.112, 0.0625),
        (0.118, 0.0625),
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
                    for z_hook in hook_z_levels:
                        if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                            ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                            ctx['last_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                            ctx['hook_phi'] = phi
                            ctx['hook_yaw_cmd'] = yaw_cmd
                            ctx['hook_z'] = z_hook
                            ctx['hook_lx_c'] = lx_c
                            return True
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx)


def compute_pull_dist(cube_xy, base_xy, u_pull, r_target, gap):
    d_vec = cube_xy - base_xy
    dist = float(np.linalg.norm(d_vec))
    if dist <= r_target:
        return 0.0
    b = float(np.dot(d_vec, u_pull))
    if b >= 0.0:
        return 0.0
    t_closest = -b
    r_min = float(np.linalg.norm(d_vec + u_pull * t_closest))
    if r_min < r_target:
        t_hit = -b - math.sqrt(max(0.0, r_target * r_target - r_min * r_min))
    else:
        t_hit = t_closest
    return min(0.58, max(0.0, t_hit + gap))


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
        pull_ang = phi + math.pi - 0.05
        u_pull = np.array([math.cos(pull_ang), math.sin(pull_ang)], dtype=float)

    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.44
    pull_dist = compute_pull_dist(cube_xy, base_xy, u_pull, r_target, gap)

    n_steps = max(1, int(math.ceil(pull_dist / 0.035)))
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

    ctx['last_tcp_xy'] = last_xy.copy()
    if not robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.11], yaw_cmd):
        robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.085], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    for retry_idx in range(2):
        last_xy = ctx.get('last_tcp_xy', None)
        if last_xy is not None:
            yaw_cmd = float(ctx['hook_yaw_cmd'])
            z_clear = float(ctx['hook_z']) + 0.12
            v_back = base_xy - last_xy
            n_back = float(np.linalg.norm(v_back))
            if n_back > 1e-6:
                shift = min(0.14, max(0.0, n_back - 0.30))
                clear_xy = last_xy + (v_back / n_back) * shift
                if not robot.move([float(clear_xy[0]), float(clear_xy[1]), z_clear], yaw_cmd):
                    robot.move([float(last_xy[0]), float(last_xy[1]), z_clear], yaw_cmd)
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) < 0.56:
            ctx['cube_xyz'] = new_cube
            break
        ctx['cube_xyz'] = new_cube
        if execute_hook(robot, ctx):
            execute_pull(robot, ctx)
        else:
            break