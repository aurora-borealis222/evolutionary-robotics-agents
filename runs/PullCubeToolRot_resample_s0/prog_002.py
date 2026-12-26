def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
    else:
        ctx['cube_xyz'] = np.array([0.2, 0.0, 0.02], dtype=float)

    raw_pts = robot.color_points('red')
    pts = np.asarray(raw_pts, dtype=float) if raw_pts is not None else np.empty((0, 3), dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 10:
        tool_res = robot.find_color('red')
        if tool_res is not None:
            tool_xyz, tool_yaw = tool_res
            ctx['tool_xyz'] = np.array([float(tool_xyz[0]), float(tool_xyz[1]), 0.025], dtype=float)
            ctx['tool_yaw'] = float(tool_yaw)
        else:
            ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
            ctx['tool_yaw'] = 0.0
        return

    z_top = float(np.percentile(pts[:, 2], 95))
    top_mask = pts[:, 2] >= (z_top - 0.015)
    if int(np.sum(top_mask)) >= 20:
        xy_all = pts[top_mask, :2]
    else:
        xy_all = pts[:, :2]

    if xy_all.shape[0] > 400:
        stride = max(1, xy_all.shape[0] // 400)
        xy_coarse = xy_all[::stride]
    else:
        xy_coarse = xy_all

    def score_pose(theta, xy):
        c = math.cos(theta)
        s = math.sin(theta)
        u = c * xy[:, 0] + s * xy[:, 1]
        v = -s * xy[:, 0] + c * xy[:, 1]
        u_lo, u_hi = np.percentile(u, [0.5, 99.5])
        v_lo, v_hi = np.percentile(v, [0.5, 99.5])
        u_span = u_hi - u_lo
        v_span = v_hi - v_lo
        u0 = 0.5 * (u_lo + u_hi - 0.20)
        v0 = 0.5 * (v_lo + v_hi - 0.075)
        ur = u - u0
        vr = v - v0
        du1 = np.maximum(0.0, np.maximum(-ur, ur - 0.20))
        dv1 = np.maximum(0.0, np.maximum(-0.025 - vr, vr - 0.025))
        d1_sq = du1 * du1 + dv1 * dv1
        du2 = np.maximum(0.0, np.maximum(0.15 - ur, ur - 0.20))
        dv2 = np.maximum(0.0, np.maximum(-vr, vr - 0.10))
        d2_sq = du2 * du2 + dv2 * dv2
        d_sq = np.minimum(d1_sq, d2_sq)
        span_err = (u_span - 0.20) ** 2 + (v_span - 0.125) ** 2
        loss = float(np.mean(np.minimum(d_sq, 0.01))) + span_err
        ox = float(u0 * c - v0 * s)
        oy = float(u0 * s + v0 * c)
        return loss, ox, oy

    best_loss = float('inf')
    best_theta = 0.0
    best_ox = 0.0
    best_oy = 0.0

    for theta in np.linspace(-math.pi, math.pi, 180, endpoint=False):
        loss, ox, oy = score_pose(float(theta), xy_coarse)
        if loss < best_loss:
            best_loss = loss
            best_theta = float(theta)
            best_ox = ox
            best_oy = oy

    center_theta = best_theta
    for theta in center_theta + np.linspace(-0.05, 0.05, 51):
        loss, ox, oy = score_pose(float(theta), xy_all)
        if loss < best_loss:
            best_loss = loss
            best_theta = float(theta)
            best_ox = ox
            best_oy = oy

    center_theta = best_theta
    for theta in center_theta + np.linspace(-0.004, 0.004, 41):
        loss, ox, oy = score_pose(float(theta), xy_all)
        if loss < best_loss:
            best_loss = loss
            best_theta = float(theta)
            best_ox = ox
            best_oy = oy

    best_theta = math.atan2(math.sin(best_theta), math.cos(best_theta))
    ctx['tool_xyz'] = np.array([best_ox, best_oy, 0.025], dtype=float)
    ctx['tool_yaw'] = float(best_theta)


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = float(ctx['tool_yaw'])
    u_grasp = 0.04
    v_grasp = 0.0
    z_grasp = 0.025
    z_lift = 0.14

    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + u_grasp * c - v_grasp * s
    gy = float(tool_xyz[1]) + u_grasp * s + v_grasp * c

    robot.open()
    robot.move(np.array([gx, gy, z_lift], dtype=float), tool_yaw)
    if not robot.move(np.array([gx, gy, z_grasp], dtype=float), tool_yaw):
        robot.move(np.array([gx, gy, z_grasp + 0.005], dtype=float), tool_yaw)
    robot.close()
    robot.move(np.array([gx, gy, z_lift], dtype=float), tool_yaw)

    ctx['u_grasp'] = u_grasp
    ctx['v_grasp'] = v_grasp
    ctx['z_grasp'] = z_grasp


def hook(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'], dtype=float)[:2]
    u_grasp = float(ctx.get('u_grasp', 0.04))
    v_grasp = float(ctx.get('v_grasp', 0.0))

    to_base = base_xy - cube_xy
    dist_to_base = float(np.linalg.norm(to_base))
    if dist_to_base < 1e-6:
        u_pull = np.array([-1.0, 0.0], dtype=float)
    else:
        u_pull = to_base / dist_to_base
    u_away = -u_pull
    pull_angle = math.atan2(float(u_away[1]), float(u_away[0]))

    u_hook = 0.15
    v_hook = 0.0625
    dx_tool = u_hook - u_grasp
    dy_tool = v_hook - v_grasp

    candidates = [
        (math.radians(5.0), 0.045, 0.12, 0.03),
        (0.0, 0.045, 0.12, 0.03),
        (0.0, 0.038, 0.12, 0.03),
        (0.0, 0.032, 0.10, 0.03),
    ]

    hook_ok = False
    chosen_tcp = None
    chosen_yaw = pull_angle
    chosen_d_behind = 0.045

    for alpha, d_behind, z_hover, z_hook in candidates:
        hook_yaw = math.atan2(math.sin(pull_angle + alpha), math.cos(pull_angle + alpha))
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        hook_target = cube_xy + d_behind * u_away
        tcp_x = float(hook_target[0]) - (dx_tool * c - dy_tool * s)
        tcp_y = float(hook_target[1]) - (dx_tool * s + dy_tool * c)

        hover_pose = np.array([tcp_x, tcp_y, z_hover], dtype=float)
        hook_pose = np.array([tcp_x, tcp_y, z_hook], dtype=float)
        if robot.move(hover_pose, hook_yaw):
            if robot.move(hook_pose, hook_yaw):
                hook_ok = True
                chosen_tcp = hook_pose
                chosen_yaw = hook_yaw
                chosen_d_behind = d_behind
                break
            robot.move(hover_pose, hook_yaw)

    if chosen_tcp is None:
        c = math.cos(pull_angle)
        s = math.sin(pull_angle)
        hook_target = cube_xy + 0.04 * u_away
        tcp_x = float(hook_target[0]) - (dx_tool * c - dy_tool * s)
        tcp_y = float(hook_target[1]) - (dx_tool * s + dy_tool * c)
        chosen_tcp = np.array([tcp_x, tcp_y, 0.03], dtype=float)
        chosen_yaw = pull_angle
        chosen_d_behind = 0.04

    ctx['hook_tcp_xyz'] = chosen_tcp
    ctx['hook_yaw'] = float(chosen_yaw)
    ctx['u_pull'] = u_pull
    ctx['d_behind'] = float(chosen_d_behind)
    ctx['dist_to_base'] = dist_to_base
    ctx['hook_ok'] = hook_ok


def pull(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    z_lift = 0.14
    target_dist = 0.45

    for attempt in range(2):
        hook_tcp_xyz = np.asarray(ctx['hook_tcp_xyz'], dtype=float)
        hook_yaw = float(ctx['hook_yaw'])
        u_pull = np.asarray(ctx['u_pull'], dtype=float)
        d_behind = float(ctx.get('d_behind', 0.04))
        dist_to_base = float(ctx['dist_to_base'])

        pull_dist = max(0.25, (dist_to_base - target_dist) + max(0.0, d_behind - 0.02))
        n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
        cur_xyz = hook_tcp_xyz.copy()

        for step_idx in range(1, n_steps + 1):
            frac = float(step_idx) / float(n_steps)
            cand_xy = hook_tcp_xyz[:2] + frac * pull_dist * u_pull
            if float(np.linalg.norm(cand_xy - base_xy)) < 0.30:
                break
            step_pose = np.array([float(cand_xy[0]), float(cand_xy[1]), float(hook_tcp_xyz[2])], dtype=float)
            if robot.move(step_pose, hook_yaw):
                cur_xyz = step_pose
            else:
                break

        robot.move(np.array([float(cur_xyz[0]), float(cur_xyz[1]), z_lift], dtype=float), hook_yaw)

        if attempt == 0:
            cube_res = robot.find_color('blue')
            if cube_res is None:
                break
            cube_xyz, cube_yaw = cube_res
            cube_xyz = np.asarray(cube_xyz, dtype=float)
            new_dist = float(np.linalg.norm(cube_xyz[:2] - base_xy))
            ctx['cube_xyz'] = cube_xyz
            if new_dist < 0.57:
                break
            hook(robot, ctx)
        else:
            break