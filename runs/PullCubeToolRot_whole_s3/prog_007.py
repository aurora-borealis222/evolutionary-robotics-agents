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

    for yaw in np.linspace(-1.31, 1.31, 53):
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
    ctx['grasp_x_local'] = 0.03


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.13

    robot.open()
    chosen_gx = 0.03
    chosen_offset = 0.0
    chosen_z = z_grasp
    grasped = False

    for gx_local in (0.03, 0.04, 0.055, 0.07):
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in (0.0, math.pi):
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            if not robot.move([gx, gy, z_hover], grip_yaw):
                if not robot.move([gx, gy, z_grasp + 0.10], grip_yaw):
                    continue
            for zg in (z_grasp, z_grasp + 0.005):
                if robot.move([gx, gy, zg], grip_yaw):
                    robot.close()
                    if not robot.move([gx, gy, z_hover], grip_yaw):
                        robot.move([gx, gy, z_grasp + 0.10], grip_yaw)
                    chosen_gx = gx_local
                    chosen_offset = grip_offset
                    chosen_z = zg
                    grasped = True
                    break
            if grasped:
                break
        if grasped:
            break

    if not grasped:
        gx = float(tool_xyz[0]) + c * 0.04
        gy = float(tool_xyz[1]) + s * 0.04
        robot.move([gx, gy, z_hover], tool_yaw)
        robot.move([gx, gy, z_grasp], tool_yaw)
        robot.close()
        robot.move([gx, gy, z_hover], tool_yaw)
        chosen_gx = 0.04
        chosen_offset = 0.0
        chosen_z = z_grasp

    ctx['z_grasp'] = chosen_z
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx
    ctx['tool_grasped'] = grasped


def execute_hook(robot, ctx, attempt=0):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.03))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook_levels = [z_grasp + 0.005, z_grasp + 0.009]
    hover_levels = [z_grasp + 0.12, z_grasp + 0.09]

    if attempt % 3 == 0:
        delta_candidates = [0.08, 0.0, 0.15, -0.06, -0.14, 0.24, -0.24, -0.35, 0.35, -0.45, 0.45, -0.55]
        pocket_candidates = [
            (0.100, 0.065),
            (0.108, 0.065),
            (0.115, 0.065),
            (0.122, 0.065),
            (0.125, 0.072),
        ]
    elif attempt % 3 == 1:
        delta_candidates = [0.0, 0.14, -0.08, 0.22, -0.18, -0.30, 0.30, -0.42, 0.42, -0.55]
        pocket_candidates = [
            (0.108, 0.060),
            (0.116, 0.062),
            (0.100, 0.068),
            (0.124, 0.068),
        ]
    else:
        delta_candidates = [-0.10, 0.12, -0.22, 0.24, -0.35, 0.0, 0.35, -0.48, 0.48]
        pocket_candidates = [
            (0.114, 0.066),
            (0.105, 0.062),
            (0.122, 0.062),
            (0.125, 0.074),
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
                    for z_hook in z_hook_levels:
                        if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                            ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                            ctx['hook_phi'] = phi
                            ctx['hook_yaw_cmd'] = yaw_cmd
                            ctx['hook_z'] = z_hook
                            ctx['hook_lx_c'] = lx_c
                            ctx['hook_ly_c'] = ly_c
                            return True
                    break
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx, 0)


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
    if u_loc_y >= 0.02:
        u_pull = u_radial
    else:
        alpha = 0.08
        ca = math.cos(alpha)
        sa = math.sin(alpha)
        u_pull = np.array([-ca * c - sa * s, -ca * s + sa * c], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.58)

    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.25:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            mid_xy = 0.5 * (last_xy + p_xy)
            if float(np.linalg.norm(mid_xy - base_xy)) >= 0.25:
                if robot.move([float(mid_xy[0]), float(mid_xy[1]), z_hook], yaw_cmd):
                    last_xy = mid_xy
            break

    z_clear = z_hook + 0.16
    if not robot.move([float(last_xy[0]), float(last_xy[1]), z_clear], yaw_cmd):
        z_clear = z_hook + 0.12
        if not robot.move([float(last_xy[0]), float(last_xy[1]), z_clear], yaw_cmd):
            z_clear = z_hook + 0.09
            robot.move([float(last_xy[0]), float(last_xy[1]), z_clear], yaw_cmd)

    ctx['last_pull_xy'] = last_xy
    ctx['last_clear_z'] = z_clear


def detect_cube_clear(robot, ctx):
    check = robot.find_color('blue')
    if check is not None:
        return np.array(check[0], dtype=float)
    last_xy = ctx.get('last_pull_xy', None)
    z_clear = float(ctx.get('last_clear_z', 0.16))
    yaw_cmd = float(ctx.get('hook_yaw_cmd', 0.0))
    if last_xy is not None:
        for dx, dy in ((-0.12, -0.10), (-0.12, 0.10), (0.0, -0.15)):
            if robot.move([float(last_xy[0]) + dx, float(last_xy[1]) + dy, z_clear], yaw_cmd):
                check = robot.find_color('blue')
                if check is not None:
                    return np.array(check[0], dtype=float)
    return None


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        if not execute_hook(robot, ctx, 0):
            return
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    prev_cube = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    execute_pull(robot, ctx)

    attempt = 1
    for retry_idx in range(3):
        new_cube = detect_cube_clear(robot, ctx)
        if new_cube is None:
            break
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist < 0.56:
            ctx['cube_xyz'] = new_cube
            break
        moved = float(np.linalg.norm(new_cube[:2] - prev_cube))
        prev_cube = new_cube[:2].copy()
        ctx['cube_xyz'] = new_cube
        if moved < 0.05:
            use_attempt = attempt
            attempt += 1
        else:
            use_attempt = 0
        if execute_hook(robot, ctx, use_attempt):
            execute_pull(robot, ctx)
        else:
            if not execute_hook(robot, ctx, use_attempt + 1):
                break
            execute_pull(robot, ctx)