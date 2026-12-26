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
    if tool_z < 0.005 or tool_z > 0.050:
        tool_z = 0.025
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


def cube_half_extent(cube_yaw, phi):
    if cube_yaw is None:
        return 0.0283
    ang = float(cube_yaw) - float(phi)
    return 0.02 * (abs(math.cos(ang)) + abs(math.sin(ang)))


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
    ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_base = float(tool_xyz[2]) + 0.002

    gx_candidates = [0.04, 0.045, 0.055, 0.03, 0.07]
    offset_candidates = [0.0, math.pi]
    hover_offsets = [0.12, 0.095]
    grasp_offsets = [0.0, 0.005]

    robot.open()
    grasped = False
    chosen_gx = 0.04
    chosen_offset = 0.0
    chosen_z = z_base
    chosen_hover = z_base + 0.12
    chosen_xy = [float(tool_xyz[0]) + c * 0.04, float(tool_xyz[1]) + s * 0.04]

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in offset_candidates:
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            for h_off in hover_offsets:
                z_hover = z_base + h_off
                if not robot.move([gx, gy, z_hover], grip_yaw):
                    continue
                for g_off in grasp_offsets:
                    z_grasp = z_base + g_off
                    if robot.move([gx, gy, z_grasp], grip_yaw):
                        grasped = True
                        chosen_gx = gx_local
                        chosen_offset = grip_offset
                        chosen_z = z_grasp
                        chosen_hover = z_hover
                        chosen_xy = [gx, gy]
                        break
                if grasped:
                    break
            if grasped:
                break
        if grasped:
            break

    robot.close()
    grip_yaw_final = norm_angle(tool_yaw + chosen_offset)
    if not robot.move([chosen_xy[0], chosen_xy[1], chosen_hover], grip_yaw_final):
        robot.move([chosen_xy[0], chosen_xy[1], chosen_z + 0.09], grip_yaw_final)

    ctx['z_grasp'] = chosen_z
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx


def try_hook_pose(robot, ctx, lx_c, ly_c, delta, phi_radial, hover_levels, z_hook, min_clear):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = ctx.get('cube_yaw', None)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    phi = norm_angle(phi_radial + delta)
    h_cube = cube_half_extent(cube_yaw, phi)
    if (0.15 - lx_c - h_cube) < min_clear:
        return False
    if (ly_c - 0.025 - h_cube) < min_clear:
        return False

    yaw_cmd = norm_angle(phi + grip_offset)
    c = math.cos(phi)
    s = math.sin(phi)
    rx_off = lx_c - gx_local
    ry_off = ly_c
    tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
    tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)

    if math.hypot(tcp_x - float(base_xy[0]), tcp_y - float(base_xy[1])) < 0.29:
        return False

    for z_hover in hover_levels:
        if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
            if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                ctx['hook_phi'] = phi
                ctx['hook_yaw_cmd'] = yaw_cmd
                ctx['hook_z'] = z_hook
                ctx['hook_lx_c'] = lx_c
                ctx['hook_ly_c'] = ly_c
                ctx['hook_h_cube'] = h_cube
                return True
    return False


def execute_hook(robot, ctx, retry_mode=0):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = ctx.get('cube_yaw', None)
    z_grasp = float(ctx.get('z_grasp', 0.027))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = max(0.032, z_grasp + 0.008)
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075, z_grasp + 0.12]

    if retry_mode == 0:
        t1_deltas = [0.08, 0.14, 0.02, 0.20]
    else:
        t1_deltas = [0.12, 0.04, -0.06, 0.22]

    for delta in t1_deltas:
        phi = norm_angle(phi_radial + delta)
        h_cube = cube_half_extent(cube_yaw, phi)
        lx_hi = min(0.114, 0.15 - h_cube - 0.018)
        ly_hi = max(0.064, min(0.074, 0.025 + h_cube + 0.018))
        if try_hook_pose(robot, ctx, lx_hi, ly_hi, delta, phi_radial, hover_levels, z_hook, 0.012):
            return True

    t2_pockets = [
        (0.112, 0.064),
        (0.116, 0.064),
        (0.120, 0.066),
        (0.112, 0.068),
        (0.116, 0.060),
    ]
    t2_deltas = [0.08, 0.0, 0.16, -0.08, 0.24, -0.15]
    for lx_c, ly_c in t2_pockets:
        for delta in t2_deltas:
            if try_hook_pose(robot, ctx, lx_c, ly_c, delta, phi_radial, hover_levels, z_hook, 0.005):
                return True

    t3_pockets = [
        (0.114, 0.064),
        (0.120, 0.068),
        (0.124, 0.072),
        (0.126, 0.076),
    ]
    t3_deltas = [-0.25, -0.35, -0.45, -0.55, -0.68, -0.80, 0.32, 0.42]
    for lx_c, ly_c in t3_pockets:
        for delta in t3_deltas:
            if try_hook_pose(robot, ctx, lx_c, ly_c, delta, phi_radial, hover_levels, z_hook, 0.002):
                return True

    t4_pockets = [
        (0.126, 0.078),
        (0.128, 0.070),
        (0.122, 0.056),
    ]
    t4_deltas = [-0.10, 0.0, 0.10, -0.30, -0.50, -0.70, 0.30, 0.50, -0.90]
    for lx_c, ly_c in t4_pockets:
        for delta in t4_deltas:
            if try_hook_pose(robot, ctx, lx_c, ly_c, delta, phi_radial, hover_levels, z_hook, -0.005):
                return True

    return False


def hook(robot, ctx):
    execute_hook(robot, ctx, retry_mode=0)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.112))
    h_cube = float(ctx.get('hook_h_cube', 0.02))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    e_x = np.array([c, s], dtype=float)
    e_y = np.array([-s, c], dtype=float)

    u_loc_y = float(np.dot(u_radial, e_y))
    if u_loc_y >= 0.06:
        u_pull = u_radial
    else:
        alpha = 0.06
        u_pull = -math.cos(alpha) * e_x + math.sin(alpha) * e_y
        u_pull = u_pull / float(np.linalg.norm(u_pull))

    cos_rad = max(0.35, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - h_cube)
    r_target = 0.42
    max_useful = dist * cos_rad + gap
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, max_useful, 0.58)

    n_steps = max(1, int(math.ceil(pull_dist / 0.035)))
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

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.095], yaw_cmd)
    ctx['last_tcp_xy'] = last_xy
    ctx['last_lift_z'] = z_hook + 0.095


def locate_cube_after_pull(robot, ctx):
    check = robot.find_color('blue')
    if check is not None:
        return check
    if 'last_tcp_xy' in ctx:
        base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
        last_xy = np.asarray(ctx['last_tcp_xy'], dtype=float)
        z_up = float(ctx.get('last_lift_z', 0.13)) + 0.03
        yaw_cmd = float(ctx.get('hook_yaw_cmd', 0.0))
        vec = base_xy - last_xy
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            park_xy = last_xy + (vec / nrm) * min(0.10, max(0.0, nrm - 0.28))
            robot.move([float(park_xy[0]), float(park_xy[1]), z_up], yaw_cmd)
            check = robot.find_color('blue')
    return check


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    prev_dist = float(np.linalg.norm(np.asarray(ctx['cube_xyz'][:2], dtype=float) - base_xy))
    execute_pull(robot, ctx)

    for attempt in range(2):
        check = locate_cube_after_pull(robot, ctx)
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist < 0.57:
            ctx['cube_xyz'] = new_cube
            ctx['cube_yaw'] = float(check[1])
            break
        retry_mode = 1 if (prev_dist - new_dist) < 0.04 else 0
        prev_dist = new_dist
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = float(check[1])
        if execute_hook(robot, ctx, retry_mode=retry_mode):
            execute_pull(robot, ctx)
        else:
            break