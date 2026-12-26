def l_dist_sq(lx, ly):
    dhx = np.maximum(np.maximum(0.0 - lx, 0.0), lx - 0.20)
    dhy = np.maximum(np.maximum(-0.025 - ly, 0.0), ly - 0.025)
    dh = dhx * dhx + dhy * dhy
    dkx = np.maximum(np.maximum(0.15 - lx, 0.0), lx - 0.20)
    dky = np.maximum(np.maximum(0.0 - ly, 0.0), ly - 0.10)
    dk = dkx * dkx + dky * dky
    return np.minimum(dh, dk)


def score_tool_angle(pts2d, theta, pct):
    c = math.cos(theta)
    s = math.sin(theta)
    u = pts2d[:, 0] * c + pts2d[:, 1] * s
    v = -pts2d[:, 0] * s + pts2d[:, 1] * c
    if pct > 0.0:
        u_min, u_max = np.percentile(u, [pct, 100.0 - pct])
        v_min, v_max = np.percentile(v, [pct, 100.0 - pct])
    else:
        u_min = float(np.min(u))
        u_max = float(np.max(u))
        v_min = float(np.min(v))
        v_max = float(np.max(v))
    u_span = u_max - u_min
    v_span = v_max - v_min
    ou = 0.5 * (u_min + u_max) - 0.10
    ov = 0.5 * (v_min + v_max) - 0.0375
    d2 = l_dist_sq(u - ou, v - ov)
    span_err = (u_span - 0.20) ** 2 + (v_span - 0.125) ** 2
    return float(np.mean(d2) + 0.5 * span_err), ou, ov, u, v, u_min, u_max, v_min, v_max


def tool_to_tcp(target_world_xy, target_local_xy, grasp_local_xy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = target_local_xy[0] - grasp_local_xy[0]
    dy = target_local_xy[1] - grasp_local_xy[1]
    tcp_x = target_world_xy[0] - (dx * c - dy * s)
    tcp_y = target_world_xy[1] - (dx * s + dy * c)
    return np.array([tcp_x, tcp_y], dtype=float)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float).copy()

    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise RuntimeError('Red tool points not found')

    z_vals = pts[:, 2]
    z_top = float(np.percentile(z_vals, 95))
    top_mask = z_vals >= (z_top - 0.015)
    if int(np.sum(top_mask)) >= 40:
        pts2d = pts[top_mask, :2]
    else:
        pts2d = pts[:, :2]

    if pts2d.shape[0] > 600:
        stride = max(1, pts2d.shape[0] // 600)
        sub = pts2d[::stride]
    else:
        sub = pts2d

    pct_sub = 0.5 if sub.shape[0] >= 150 else 0.0
    best_score = float('inf')
    best_theta = 0.0
    for theta in np.linspace(-math.pi, math.pi, 360, endpoint=False):
        sc, ou, ov, u, v, u_min, u_max, v_min, v_max = score_tool_angle(sub, float(theta), pct_sub)
        if sc < best_score:
            best_score = sc
            best_theta = float(theta)

    if pts2d.shape[0] > 2000:
        stride_fine = max(1, pts2d.shape[0] // 2000)
        fine_pts = pts2d[::stride_fine]
    else:
        fine_pts = pts2d

    pct_fine = 0.5 if fine_pts.shape[0] >= 150 else 0.0
    fine_best_score = float('inf')
    fine_best_theta = best_theta
    for theta in np.linspace(best_theta - 0.07, best_theta + 0.07, 81):
        sc, ou, ov, u, v, u_min, u_max, v_min, v_max = score_tool_angle(fine_pts, float(theta), pct_fine)
        if sc < fine_best_score:
            fine_best_score = sc
            fine_best_theta = float(theta)

    fine_best_theta = math.atan2(math.sin(fine_best_theta), math.cos(fine_best_theta))
    sc, ou, ov, u, v, u_min, u_max, v_min, v_max = score_tool_angle(pts2d, fine_best_theta, 0.5 if pts2d.shape[0] >= 150 else 0.0)

    handle_mask = (u - u_min >= 0.01) & (u - u_min <= 0.13)
    if int(np.sum(handle_mask)) >= 30:
        vh = v[handle_mask]
        vh_lo, vh_hi = np.percentile(vh, [2.0, 98.0])
        ov_handle = 0.5 * (float(vh_lo) + float(vh_hi))
        ov = 0.5 * (ov + ov_handle)

    c = math.cos(fine_best_theta)
    s = math.sin(fine_best_theta)
    ox = ou * c - ov * s
    oy = ou * s + ov * c

    tool_xyz = np.array([ox, oy, 0.025], dtype=float)
    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(fine_best_theta)
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = ctx['tool_yaw']
    lx_grasp = 0.05
    ly_grasp = 0.0
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0] + lx_grasp * c - ly_grasp * s)
    gy = float(tool_xyz[1] + lx_grasp * s + ly_grasp * c)

    z_approach = 0.16
    z_grasp = 0.025
    z_lift = 0.16

    robot.open()
    robot.move(np.array([gx, gy, z_approach], dtype=float), tool_yaw)
    robot.move(np.array([gx, gy, z_grasp], dtype=float), tool_yaw)
    robot.close()
    robot.move(np.array([gx, gy, z_lift], dtype=float), tool_yaw)

    ctx['grasp_local'] = np.array([lx_grasp, ly_grasp], dtype=float)
    ctx['z_lift'] = z_lift


def hook(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'], dtype=float)[:2]
    grasp_local = ctx['grasp_local']
    hook_local = np.array([0.15, 0.0625], dtype=float)
    z_lift = float(ctx.get('z_lift', 0.16))

    to_cube = cube_xy - base_xy
    dist_cube = float(np.linalg.norm(to_cube))
    if dist_cube < 1e-6:
        dir_out = np.array([1.0, 0.0], dtype=float)
    else:
        dir_out = to_cube / dist_cube
    base_yaw = math.atan2(dir_out[1], dir_out[0])

    yaw_candidates = [base_yaw, 0.0]
    d_candidates = [0.045, 0.038, 0.032]
    z_candidates = [0.028, 0.032, 0.036]

    chosen = None
    for yaw in yaw_candidates:
        hdir = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        for d_behind in d_candidates:
            hook_world = cube_xy + d_behind * hdir
            tcp_xy = tool_to_tcp(hook_world, hook_local, grasp_local, yaw)
            if robot.move(np.array([tcp_xy[0], tcp_xy[1], z_lift], dtype=float), yaw):
                for z_hook in z_candidates:
                    if robot.move(np.array([tcp_xy[0], tcp_xy[1], z_hook], dtype=float), yaw):
                        chosen = (tcp_xy, yaw, hdir, z_hook, d_behind)
                        break
                if chosen is not None:
                    break
        if chosen is not None:
            break

    if chosen is None:
        raise RuntimeError('Failed to place hook behind cube')

    tcp_xy, yaw, hdir, z_hook, d_behind = chosen
    ctx['hook_tcp_xy'] = tcp_xy
    ctx['hook_yaw'] = yaw
    ctx['hook_dir'] = hdir
    ctx['hook_z'] = z_hook
    ctx['hook_d_behind'] = d_behind


def pull(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    z_lift = float(ctx.get('z_lift', 0.16))
    grasp_local = ctx['grasp_local']
    hook_local = np.array([0.15, 0.0625], dtype=float)

    for attempt in range(2):
        start_tcp = np.asarray(ctx['hook_tcp_xy'], dtype=float)
        hook_yaw = float(ctx['hook_yaw'])
        hook_dir = np.asarray(ctx['hook_dir'], dtype=float)
        z_hook = float(ctx['hook_z'])
        d_behind = float(ctx['hook_d_behind'])
        cube_xy = np.asarray(ctx['cube_xyz'], dtype=float)[:2]

        cube_proj = float(np.dot(cube_xy - base_xy, hook_dir))
        hook_face_proj = cube_proj + d_behind
        goal_cube_dist = 0.43
        pull_dist = max(0.0, hook_face_proj - (goal_cube_dist + 0.02))

        step_size = 0.03
        n_steps = max(1, int(math.ceil(pull_dist / step_size)))
        cur_tcp = start_tcp.copy()
        for k in range(1, n_steps + 1):
            frac = float(k) / float(n_steps)
            target_xy = start_tcp - (frac * pull_dist) * hook_dir
            if not robot.move(np.array([target_xy[0], target_xy[1], z_hook], dtype=float), hook_yaw):
                break
            cur_tcp = target_xy

        robot.move(np.array([cur_tcp[0], cur_tcp[1], z_lift], dtype=float), hook_yaw)

        if attempt == 0:
            cube_res = robot.find_color('blue')
            if cube_res is None:
                break
            new_cube = np.asarray(cube_res[0], dtype=float).copy()
            new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
            ctx['cube_xyz'] = new_cube
            if new_dist < 0.56:
                break

            to_cube = new_cube[:2] - base_xy
            if new_dist < 1e-6:
                break
            dir_out = to_cube / new_dist
            retry_yaw = math.atan2(dir_out[1], dir_out[0])
            retry_d = 0.045
            hook_world = new_cube[:2] + retry_d * dir_out
            retry_tcp = tool_to_tcp(hook_world, hook_local, grasp_local, retry_yaw)
            if not robot.move(np.array([retry_tcp[0], retry_tcp[1], z_lift], dtype=float), retry_yaw):
                break
            if not robot.move(np.array([retry_tcp[0], retry_tcp[1], z_hook], dtype=float), retry_yaw):
                break
            ctx['hook_tcp_xy'] = retry_tcp
            ctx['hook_yaw'] = retry_yaw
            ctx['hook_dir'] = dir_out
            ctx['hook_d_behind'] = retry_d
        else:
            cube_res = robot.find_color('blue')
            if cube_res is not None:
                ctx['cube_xyz'] = np.asarray(cube_res[0], dtype=float).copy()