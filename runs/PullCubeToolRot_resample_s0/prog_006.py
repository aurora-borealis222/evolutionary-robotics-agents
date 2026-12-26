def score_tool_angle(pts_2d, theta, pct_lo, pct_hi):
    c = math.cos(theta)
    s = math.sin(theta)
    u = c * pts_2d[:, 0] + s * pts_2d[:, 1]
    v = -s * pts_2d[:, 0] + c * pts_2d[:, 1]
    u_lo, u_hi = np.percentile(u, [pct_lo, pct_hi])
    v_lo, v_hi = np.percentile(v, [pct_lo, pct_hi])
    span_u = float(u_hi - u_lo)
    span_v = float(v_hi - v_lo)
    u0 = float(0.5 * (u_lo + u_hi) - 0.10)
    v0 = float(0.5 * (v_lo + v_hi) - 0.0375)
    du = u - u0
    dv = v - v0
    dh_u = np.maximum(0.0, np.maximum(-du, du - 0.20))
    dh_v = np.maximum(0.0, np.maximum(-0.025 - dv, dv - 0.025))
    dh2 = dh_u * dh_u + dh_v * dh_v
    dk_u = np.maximum(0.0, np.maximum(0.15 - du, du - 0.20))
    dk_v = np.maximum(0.0, np.maximum(-dv, dv - 0.10))
    dk2 = dk_u * dk_u + dk_v * dk_v
    d2 = np.minimum(dh2, dk2)
    bbox_err = (span_u - 0.20) ** 2 + (span_v - 0.125) ** 2
    l_err = float(np.mean(d2))
    return l_err + 0.5 * bbox_err, u0, v0


def compute_hook_pose(cube_xyz, dx_grasp, margin, yaw_offset, base_x, base_y):
    vx = float(cube_xyz[0] - base_x)
    vy = float(cube_xyz[1] - base_y)
    dist = math.hypot(vx, vy)
    if dist < 1e-6:
        return None
    ux = vx / dist
    uy = vy / dist
    radial_yaw = math.atan2(vy, vx)
    hook_yaw = math.atan2(math.sin(radial_yaw + yaw_offset), math.cos(radial_yaw + yaw_offset))
    c = math.cos(hook_yaw)
    s = math.sin(hook_yaw)
    off_x = 0.15 - dx_grasp
    off_y = 0.058
    target_x = float(cube_xyz[0]) + margin * ux
    target_y = float(cube_xyz[1]) + margin * uy
    tcp_x = target_x - (c * off_x - s * off_y)
    tcp_y = target_y - (s * off_x + c * off_y)
    return tcp_x, tcp_y, hook_yaw, ux, uy, dist


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        return False
    cube_xyz = np.asarray(cube_res[0], dtype=float)

    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 10:
        return False
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < 10:
        return False

    z_p95 = float(np.percentile(pts[:, 2], 95))
    top_mask = pts[:, 2] >= (z_p95 - 0.012)
    if int(np.sum(top_mask)) >= 30:
        top_pts = pts[top_mask]
    else:
        top_pts = pts

    z_top = float(np.median(top_pts[:, 2]))
    tool_z = z_top - 0.025
    xy = top_pts[:, :2]
    xy_mean = np.mean(xy, axis=0)
    xy_c = xy - xy_mean

    if xy_c.shape[0] > 600:
        idx = np.linspace(0, xy_c.shape[0] - 1, 600, dtype=int)
        xy_sub = xy_c[idx]
    else:
        xy_sub = xy_c

    best_score = float('inf')
    best_theta = 0.0
    for theta in np.linspace(-math.pi, math.pi, 181):
        sc, u0, v0 = score_tool_angle(xy_sub, float(theta), 0.3, 99.7)
        if sc < best_score:
            best_score = sc
            best_theta = float(theta)

    fine_thetas = np.linspace(
        best_theta - math.radians(3.0),
        best_theta + math.radians(3.0),
        61,
    )
    for theta in fine_thetas:
        sc, u0, v0 = score_tool_angle(xy_c, float(theta), 0.2, 99.8)
        if sc < best_score:
            best_score = sc
            best_theta = float(theta)

    final_score, u0, v0 = score_tool_angle(xy_c, best_theta, 0.1, 99.9)
    c = math.cos(best_theta)
    s = math.sin(best_theta)
    tool_x = float(xy_mean[0]) + c * u0 - s * v0
    tool_y = float(xy_mean[1]) + s * u0 + c * v0
    tool_yaw = math.atan2(s, c)

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['cube_xyz'] = cube_xyz
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    return True


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    dx_grasp = 0.04

    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    grasp_xyz = np.array([
        tool_xyz[0] + c * dx_grasp,
        tool_xyz[1] + s * dx_grasp,
        tool_xyz[2],
    ], dtype=float)

    robot.open()

    above_ok = False
    for dz in (0.12, 0.09, 0.07):
        above_xyz = grasp_xyz + np.array([0.0, 0.0, dz], dtype=float)
        if robot.move(above_xyz, tool_yaw):
            above_ok = True
            break
    if not above_ok:
        return False

    if not robot.move(grasp_xyz, tool_yaw):
        return False

    robot.close()

    lift_z = float(tool_xyz[2]) + 0.10
    lift_xyz = np.array([grasp_xyz[0], grasp_xyz[1], lift_z], dtype=float)
    if not robot.move(lift_xyz, tool_yaw):
        lift_z = float(tool_xyz[2]) + 0.075
        lift_xyz[2] = lift_z
        if not robot.move(lift_xyz, tool_yaw):
            return False

    ctx['dx_grasp'] = dx_grasp
    ctx['grasp_xyz'] = grasp_xyz
    ctx['lift_z'] = lift_z
    return True


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    tool_z = float(ctx['tool_xyz'][2])
    dx_grasp = float(ctx.get('dx_grasp', 0.04))
    base_xy = ctx.get('base_xy', np.array([-0.615, 0.0], dtype=float))
    base_x = float(base_xy[0])
    base_y = float(base_xy[1])

    z_hook = tool_z + 0.005
    hover_candidates = (tool_z + 0.10, tool_z + 0.075)
    pose_candidates = (
        (0.040, -0.07),
        (0.036, -0.05),
        (0.033, 0.0),
        (0.029, 0.0),
        (0.033, 0.05),
    )

    for margin, yaw_offset in pose_candidates:
        pose = compute_hook_pose(cube_xyz, dx_grasp, margin, yaw_offset, base_x, base_y)
        if pose is None:
            return False
        tcp_x, tcp_y, hook_yaw, ux, uy, dist = pose
        for z_hover in hover_candidates:
            hover_xyz = np.array([tcp_x, tcp_y, z_hover], dtype=float)
            if not robot.move(hover_xyz, hook_yaw):
                continue
            hook_xyz = np.array([tcp_x, tcp_y, z_hook], dtype=float)
            if robot.move(hook_xyz, hook_yaw):
                ctx['hook_tcp'] = hook_xyz
                ctx['hook_yaw'] = hook_yaw
                ctx['pull_dir'] = np.array([-ux, -uy], dtype=float)
                ctx['z_hook'] = z_hook
                ctx['z_hover'] = z_hover
                ctx['cube_dist'] = dist
                return True
    return False


def pull(robot, ctx):
    base_xy = ctx.get('base_xy', np.array([-0.615, 0.0], dtype=float))
    base_x = float(base_xy[0])
    base_y = float(base_xy[1])
    target_cube_dist = 0.42
    min_tcp_dist = 0.34
    step_size = 0.05

    for attempt in range(2):
        if attempt > 0:
            if not hook(robot, ctx):
                return False

        tcp = ctx['hook_tcp'].copy()
        hook_yaw = float(ctx['hook_yaw'])
        pull_dir = ctx['pull_dir']
        z_hover = float(ctx['z_hover'])
        cube_dist = float(ctx['cube_dist'])

        total_pull = max(0.0, cube_dist - target_cube_dist)
        pulled = 0.0
        while pulled < total_pull - 1e-4:
            step = min(step_size, total_pull - pulled)
            next_tcp = np.array([
                tcp[0] + pull_dir[0] * step,
                tcp[1] + pull_dir[1] * step,
                tcp[2],
            ], dtype=float)
            next_tcp_dist = math.hypot(next_tcp[0] - base_x, next_tcp[1] - base_y)
            if next_tcp_dist < min_tcp_dist:
                break
            if robot.move(next_tcp, hook_yaw):
                tcp = next_tcp
                pulled += step
            else:
                half_step = 0.5 * step
                half_tcp = np.array([
                    tcp[0] + pull_dir[0] * half_step,
                    tcp[1] + pull_dir[1] * half_step,
                    tcp[2],
                ], dtype=float)
                if robot.move(half_tcp, hook_yaw):
                    tcp = half_tcp
                    pulled += half_step
                else:
                    break

        lift_xyz = np.array([tcp[0], tcp[1], z_hover], dtype=float)
        robot.move(lift_xyz, hook_yaw)

        cube_res = robot.find_color('blue')
        if cube_res is None:
            return True
        new_cube_xyz = np.asarray(cube_res[0], dtype=float)
        new_dist = math.hypot(new_cube_xyz[0] - base_x, new_cube_xyz[1] - base_y)
        ctx['cube_xyz'] = new_cube_xyz
        ctx['cube_dist'] = new_dist
        if new_dist < 0.57:
            return True

    return True