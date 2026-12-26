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


def refine_l_pose(tx, ty, yaw, xy_fine, model_fine):
    best_tx = tx
    best_ty = ty
    best_yaw = yaw
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    step_xy = 0.008
    step_yaw = 0.045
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
    return best_score, best_tx, best_ty, best_yaw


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
    top_med = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_tight) >= 25:
        use_pts = top_tight
    elif len(top_med) >= 20:
        use_pts = top_med
    else:
        use_pts = pts

    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    coarse_list = []

    for yaw in np.linspace(-1.25, 1.25, 61):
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
            coarse_list.append((sc, tx, ty, yw))

    coarse_list.sort(key=lambda item: item[0])
    top_seeds = []
    for item in coarse_list:
        sc, tx, ty, yw = item
        far_enough = True
        for prev in top_seeds:
            if abs(norm_angle(yw - prev[3])) < 0.12 and math.hypot(tx - prev[1], ty - prev[2]) < 0.025:
                far_enough = False
                break
        if far_enough:
            top_seeds.append(item)
            if len(top_seeds) >= 3:
                break

    best_score = 1e9
    best_tx = cx_mean - 0.12045
    best_ty = cy_mean - 0.01705
    best_yaw = 0.0
    for sc0, tx0, ty0, yw0 in top_seeds:
        sc, tx, ty, yw = refine_l_pose(tx0, ty0, yw0, xy_fine, model_fine)
        if sc < best_score:
            best_score = sc
            best_tx = tx
            best_ty = ty
            best_yaw = yw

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
    ctx['grasp_x_local'] = 0.035


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    base_z = float(tool_xyz[2])

    gx_candidates = [0.035, 0.045, 0.055, 0.030, 0.070]
    offset_candidates = [0.0, math.pi]
    grasp_z_candidates = [base_z + 0.002, base_z + 0.006]

    robot.open()
    chosen_gx = 0.035
    chosen_offset = 0.0
    chosen_z = base_z + 0.002
    grasped = False

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in offset_candidates:
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            z_hover = base_z + 0.122
            if not robot.move([gx, gy, z_hover], grip_yaw):
                continue
            for z_try in grasp_z_candidates:
                if robot.move([gx, gy, z_try], grip_yaw):
                    robot.close()
                    chosen_gx = gx_local
                    chosen_offset = grip_offset
                    chosen_z = z_try
                    grasped = True
                    break
            if grasped:
                break
        if grasped:
            break

    if not grasped:
        gx = float(tool_xyz[0]) + c * chosen_gx
        gy = float(tool_xyz[1]) + s * chosen_gx
        grip_yaw = norm_angle(tool_yaw + chosen_offset)
        robot.move([gx, gy, chosen_z + 0.12], grip_yaw)
        robot.move([gx, gy, chosen_z], grip_yaw)
        robot.close()

    gx = float(tool_xyz[0]) + c * chosen_gx
    gy = float(tool_xyz[1]) + s * chosen_gx
    grip_yaw = norm_angle(tool_yaw + chosen_offset)
    for lift_dz in (0.12, 0.09, 0.07):
        if robot.move([gx, gy, chosen_z + lift_dz], grip_yaw):
            break

    ctx['z_grasp'] = chosen_z
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx


def execute_hook(robot, ctx, attempt=0):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.035))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    hook_z_levels = [z_grasp + 0.006, z_grasp + 0.010]
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075, z_grasp + 0.055]

    if attempt == 0:
        delta_candidates = [0.14, 0.08, 0.22, 0.0, -0.08, -0.16, 0.30, -0.24, -0.34, 0.40, -0.44]
    elif attempt == 1:
        delta_candidates = [0.22, 0.10, 0.30, 0.0, -0.12, -0.22, 0.40, -0.32, -0.42]
    else:
        delta_candidates = [0.06, 0.18, -0.06, 0.28, -0.18, 0.38, -0.30, -0.42]

    pocket_candidates = [
        (0.095, 0.068),
        (0.100, 0.066),
        (0.105, 0.065),
        (0.110, 0.063),
        (0.115, 0.0625),
        (0.120, 0.0625),
        (0.125, 0.0625),
        (0.110, 0.072),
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
                            ctx['hook_phi'] = phi
                            ctx['hook_yaw_cmd'] = yaw_cmd
                            ctx['hook_z'] = z_hook
                            ctx['hook_lx_c'] = lx_c
                            return True
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx, attempt=0)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.105))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.08:
        u_pull = u_radial
    else:
        alpha = 0.12
        ulx = -math.cos(alpha)
        uly = math.sin(alpha)
        u_pull = np.array([c * ulx - s * uly, s * ulx + c * uly], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.015)
    r_target = 0.42
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.60)

    n_steps = max(1, int(math.ceil(pull_dist / 0.03)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            mid_xy = 0.5 * (last_xy + p_xy)
            if robot.move([float(mid_xy[0]), float(mid_xy[1]), z_hook], yaw_cmd):
                last_xy = mid_xy
            break

    z_lift = z_hook + 0.12
    robot.move([float(last_xy[0]), float(last_xy[1]), z_lift], yaw_cmd)

    to_base_tcp = base_xy - last_xy
    d_tcp = float(np.linalg.norm(to_base_tcp))
    if d_tcp > 0.40:
        clear_xy = last_xy + (to_base_tcp / d_tcp) * 0.12
        if float(np.linalg.norm(clear_xy - base_xy)) >= 0.28:
            robot.move([float(clear_xy[0]), float(clear_xy[1]), z_lift], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    for retry_idx in range(1, 3):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) < 0.56:
            break
        ctx['cube_xyz'] = new_cube
        if execute_hook(robot, ctx, attempt=retry_idx):
            execute_pull(robot, ctx)
        else:
            break