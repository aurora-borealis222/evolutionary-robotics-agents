def l_shape_dist2(u, v):
    dx1 = np.maximum(np.maximum(0.0 - u, 0.0), u - 0.20)
    dy1 = np.maximum(np.maximum(-0.025 - v, 0.0), v - 0.025)
    d1 = dx1 * dx1 + dy1 * dy1
    dx2 = np.maximum(np.maximum(0.15 - u, 0.0), u - 0.20)
    dy2 = np.maximum(np.maximum(0.0 - v, 0.0), v - 0.10)
    d2 = dx2 * dx2 + dy2 * dy2
    return np.minimum(d1, d2)


def score_pose_for_theta(xy, theta, pct_lo, pct_hi):
    c = math.cos(theta)
    s = math.sin(theta)
    u = xy[:, 0] * c + xy[:, 1] * s
    v = -xy[:, 0] * s + xy[:, 1] * c
    if pct_lo > 0.0:
        u_lo, u_hi = np.percentile(u, [pct_lo, pct_hi])
        v_lo, v_hi = np.percentile(v, [pct_lo, pct_hi])
    else:
        u_lo = float(np.min(u))
        u_hi = float(np.max(u))
        v_lo = float(np.min(v))
        v_hi = float(np.max(v))
    u0 = 0.5 * (u_lo + u_hi) - 0.10
    v0 = 0.5 * (v_lo + v_hi) - 0.0375
    d2 = l_shape_dist2(u - u0, v - v0)
    span_u = float(u_hi - u_lo)
    span_v = float(v_hi - v_lo)
    span_err = (span_u - 0.20) ** 2 + (span_v - 0.125) ** 2
    cost = float(np.mean(d2)) + 0.5 * span_err
    return cost, float(u0), float(v0)


def tcp_for_tool_point(tx, ty, target_wx, target_wy, phi, gx, gy, yaw_off):
    dx_t = tx - gx
    dy_t = ty - gy
    c = math.cos(phi)
    s = math.sin(phi)
    tcp_x = target_wx - (dx_t * c - dy_t * s)
    tcp_y = target_wy - (dx_t * s + dy_t * c)
    tcp_yaw = phi - yaw_off
    return tcp_x, tcp_y, tcp_yaw


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float)
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_res[1])

    raw_pts = robot.color_points('red')
    if raw_pts is None:
        raw_pts = np.zeros((0, 3), dtype=float)
    else:
        raw_pts = np.asarray(raw_pts, dtype=float)

    if raw_pts.ndim == 2 and raw_pts.shape[1] >= 3 and len(raw_pts) > 0:
        valid = np.all(np.isfinite(raw_pts[:, :3]), axis=1)
        raw_pts = raw_pts[valid, :3]

    if len(raw_pts) < 10:
        tool_res = robot.find_color('red')
        if tool_res is None:
            raise RuntimeError('Red tool not found')
        tool_xyz = np.asarray(tool_res[0], dtype=float)
        tool_yaw = float(tool_res[1])
        ctx['tool_xyz'] = np.array([tool_xyz[0], tool_xyz[1], 0.025], dtype=float)
        ctx['tool_yaw'] = tool_yaw
        ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
        return

    z_hi = float(np.percentile(raw_pts[:, 2], 98))
    top_pts = raw_pts[(raw_pts[:, 2] >= z_hi - 0.015) & (raw_pts[:, 2] <= z_hi + 0.015)]
    if len(top_pts) >= 25:
        xy_all = top_pts[:, :2]
    else:
        xy_all = raw_pts[:, :2]

    if len(xy_all) > 500:
        stride = max(1, len(xy_all) // 500)
        xy_coarse = xy_all[::stride]
    else:
        xy_coarse = xy_all

    if len(xy_all) > 1000:
        stride_f = max(1, len(xy_all) // 1000)
        xy_fine = xy_all[::stride_f]
    else:
        xy_fine = xy_all

    angle_limit = math.pi / 3.0 + 0.12
    coarse_angles = np.linspace(-angle_limit, angle_limit, 91)
    best_cost = float('inf')
    best_theta = 0.0
    best_u0 = 0.0
    best_v0 = 0.0
    for theta in coarse_angles:
        cost, u0, v0 = score_pose_for_theta(xy_coarse, float(theta), 0.5, 99.5)
        if cost < best_cost:
            best_cost = cost
            best_theta = float(theta)
            best_u0 = u0
            best_v0 = v0

    c0 = math.cos(best_theta)
    s0 = math.sin(best_theta)
    u_init = xy_fine[:, 0] * c0 + xy_fine[:, 1] * s0 - best_u0
    v_init = -xy_fine[:, 0] * s0 + xy_fine[:, 1] * c0 - best_v0
    d2_init = l_shape_dist2(u_init, v_init)
    inlier_mask = d2_init < (0.012 ** 2)
    if int(np.sum(inlier_mask)) >= max(20, int(0.75 * len(xy_fine))):
        xy_in = xy_fine[inlier_mask]
    else:
        xy_in = xy_fine

    fine_angles = np.linspace(best_theta - 0.08, best_theta + 0.08, 41)
    for theta in fine_angles:
        cost, u0, v0 = score_pose_for_theta(xy_in, float(theta), 0.2, 99.8)
        if cost < best_cost:
            best_cost = cost
            best_theta = float(theta)
            best_u0 = u0
            best_v0 = v0

    ultra_angles = np.linspace(best_theta - 0.008, best_theta + 0.008, 17)
    for theta in ultra_angles:
        cost, u0, v0 = score_pose_for_theta(xy_in, float(theta), 0.2, 99.8)
        if cost < best_cost:
            best_cost = cost
            best_theta = float(theta)
            best_u0 = u0
            best_v0 = v0

    c_fin = math.cos(best_theta)
    s_fin = math.sin(best_theta)
    ox = best_u0 * c_fin - best_v0 * s_fin
    oy = best_u0 * s_fin + best_v0 * c_fin

    ctx['tool_xyz'] = np.array([ox, oy, 0.025], dtype=float)
    ctx['tool_yaw'] = float(best_theta)
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = ctx['tool_yaw']
    gx = 0.04
    gy = 0.0
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    wx = float(tool_xyz[0]) + gx * c - gy * s
    wy = float(tool_xyz[1]) + gx * s + gy * c

    robot.open()

    approach_z = 0.15
    for cand_z in [0.15, 0.12, 0.18]:
        if robot.move([wx, wy, cand_z], tool_yaw):
            approach_z = cand_z
            break

    grasp_z = 0.025
    grasped = False
    for cand_z in [0.025, 0.028, 0.032, 0.035]:
        if robot.move([wx, wy, cand_z], tool_yaw):
            grasp_z = cand_z
            grasped = True
            break
    if not grasped:
        gx = 0.055
        wx = float(tool_xyz[0]) + gx * c - gy * s
        wy = float(tool_xyz[1]) + gx * s + gy * c
        robot.move([wx, wy, approach_z], tool_yaw)
        for cand_z in [0.025, 0.028, 0.032, 0.035]:
            if robot.move([wx, wy, cand_z], tool_yaw):
                grasp_z = cand_z
                grasped = True
                break

    robot.close()

    lift_z = 0.15
    for cand_z in [0.15, 0.13, 0.11]:
        if robot.move([wx, wy, cand_z], tool_yaw):
            lift_z = cand_z
            break

    ctx['grasp_local'] = (gx, gy)
    ctx['grasp_xy'] = (wx, wy)
    ctx['grasp_z'] = grasp_z
    ctx['grasp_yaw_off'] = 0.0
    ctx['lift_z'] = lift_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    base_xy = ctx['base_xy']
    gx, gy = ctx['grasp_local']
    yaw_off = ctx['grasp_yaw_off']
    grasp_wx, grasp_wy = ctx['grasp_xy']
    lift_z = ctx.get('lift_z', 0.15)

    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])
    bx = float(base_xy[0])
    by = float(base_xy[1])
    dir_angle = math.atan2(cy - by, cx - bx)

    chosen_clear = 0.055
    chosen_y_pocket = 0.062
    chosen_phi = dir_angle + 0.08
    chosen_z_high = lift_z
    chosen_z_pull = 0.028
    placed_high = False

    candidates = [
        (0.055, 0.062, dir_angle + 0.08),
        (0.050, 0.062, dir_angle + 0.06),
        (0.045, 0.062, dir_angle),
        (0.040, 0.060, dir_angle),
        (0.036, 0.058, dir_angle),
        (0.036, 0.070, dir_angle),
    ]
    z_high_candidates = [0.15, 0.12, 0.10]

    for clear_behind, y_pocket, phi in candidates:
        tx_cube = 0.15 - clear_behind
        tcp_x, tcp_y, tcp_yaw = tcp_for_tool_point(
            tx_cube, y_pocket, cx, cy, phi, gx, gy, yaw_off
        )
        for z_high in z_high_candidates:
            if robot.move([tcp_x, tcp_y, z_high], tcp_yaw):
                chosen_clear = clear_behind
                chosen_y_pocket = y_pocket
                chosen_phi = phi
                chosen_z_high = z_high
                placed_high = True
                break
        if placed_high:
            break

    if not placed_high:
        robot.move([grasp_wx, grasp_wy, lift_z], dir_angle - yaw_off)
        for clear_behind, y_pocket, phi in candidates:
            tx_cube = 0.15 - clear_behind
            tcp_x, tcp_y, tcp_yaw = tcp_for_tool_point(
                tx_cube, y_pocket, cx, cy, phi, gx, gy, yaw_off
            )
            for z_high in z_high_candidates:
                if robot.move([tcp_x, tcp_y, z_high], tcp_yaw):
                    chosen_clear = clear_behind
                    chosen_y_pocket = y_pocket
                    chosen_phi = phi
                    chosen_z_high = z_high
                    placed_high = True
                    break
            if placed_high:
                break

    tx_cube = 0.15 - chosen_clear
    tcp_x, tcp_y, tcp_yaw = tcp_for_tool_point(
        tx_cube, chosen_y_pocket, cx, cy, chosen_phi, gx, gy, yaw_off
    )
    for z_pull in [0.028, 0.032, 0.036, 0.040]:
        if robot.move([tcp_x, tcp_y, z_pull], tcp_yaw):
            chosen_z_pull = z_pull
            break

    ctx['pull_dir_angle'] = dir_angle
    ctx['pull_phi'] = chosen_phi
    ctx['pull_z'] = chosen_z_pull
    ctx['pull_z_high'] = chosen_z_high
    ctx['hook_clear_behind'] = chosen_clear
    ctx['hook_y_pocket'] = chosen_y_pocket


def pull(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    base_xy = ctx['base_xy']
    gx, gy = ctx['grasp_local']
    yaw_off = ctx['grasp_yaw_off']
    dir_angle = ctx['pull_dir_angle']
    phi = ctx['pull_phi']
    z_pull = ctx['pull_z']
    clear_behind = ctx['hook_clear_behind']
    y_pocket = ctx['hook_y_pocket']

    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])
    bx = float(base_xy[0])
    by = float(base_xy[1])
    ux = math.cos(dir_angle)
    uy = math.sin(dir_angle)
    r_cube = math.hypot(cx - bx, cy - by)

    r_target = 0.45
    step_size = 0.04
    num_steps = max(1, int(math.ceil((r_cube - r_target) / step_size)))
    tx_cube = 0.15 - clear_behind

    for step_idx in range(1, num_steps + 1):
        frac = float(step_idx) / float(num_steps)
        r_now = r_cube + frac * (r_target - r_cube)
        wx = bx + r_now * ux
        wy = by + r_now * uy
        tcp_x, tcp_y, tcp_yaw = tcp_for_tool_point(
            tx_cube, y_pocket, wx, wy, phi, gx, gy, yaw_off
        )
        ok = robot.move([tcp_x, tcp_y, z_pull], tcp_yaw)
        if not ok:
            if robot.move([tcp_x, tcp_y, z_pull + 0.005], tcp_yaw):
                z_pull = z_pull + 0.005
                continue
            if r_now < 0.56:
                break

    ctx['pull_z'] = z_pull