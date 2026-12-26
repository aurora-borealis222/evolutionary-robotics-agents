def perceive(robot, ctx):
    raw_pts = robot.color_points('red')
    if raw_pts is None or len(raw_pts) == 0:
        raise RuntimeError('Red tool points not found')
    pts = np.asarray(raw_pts, dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 5:
        raise RuntimeError('Too few valid red tool points')

    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[np.abs(pts[:, 2] - z_top) < 0.005]
    if len(top_pts) < 30:
        top_pts = pts[np.abs(pts[:, 2] - z_top) < 0.01]
    if len(top_pts) < 10:
        top_pts = pts

    x_min = float(np.percentile(top_pts[:, 0], 0.5))
    x_max = float(np.percentile(top_pts[:, 0], 99.5))

    handle_pts = top_pts[top_pts[:, 0] < (x_max - 0.07)]
    if len(handle_pts) >= 5:
        oy = float(np.median(handle_pts[:, 1]))
    else:
        y_min = float(np.percentile(top_pts[:, 1], 0.5))
        y_max = float(np.percentile(top_pts[:, 1], 99.5))
        oy = 0.5 * ((y_min + 0.025) + (y_max - 0.10))

    hook_pts = top_pts[top_pts[:, 1] > (oy + 0.04)]
    if len(hook_pts) >= 5:
        ox = float(np.median(hook_pts[:, 0])) - 0.175
    else:
        ox = 0.5 * (x_min + x_max) - 0.10

    if abs(z_top - 0.05) <= 0.015:
        oz = 0.025
    else:
        oz = z_top - 0.025

    ctx['tool_xyz'] = np.array([ox, oy, oz], dtype=float)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.array(cube_res[0], dtype=float)
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool = np.asarray(ctx['tool_xyz'], dtype=float)
    gx = 0.03
    ctx['grasp_offset_x'] = gx

    grasp_x = float(tool[0]) + gx
    grasp_y = float(tool[1])
    grasp_z = float(tool[2])

    robot.open()

    hover_z = 0.12
    for z_try in (0.12, 0.10, 0.08):
        if robot.move([grasp_x, grasp_y, z_try], 0.0):
            hover_z = z_try
            break

    if not robot.move([grasp_x, grasp_y, grasp_z], 0.0):
        raise RuntimeError('Failed to reach tool grasp pose')

    robot.close()

    for z_try in (hover_z, 0.10, 0.08):
        if robot.move([grasp_x, grasp_y, z_try], 0.0):
            ctx['lift_z'] = z_try
            return
    ctx['lift_z'] = grasp_z


def hook(robot, ctx):
    cube = np.asarray(ctx['cube_xyz'], dtype=float)
    cx = float(cube[0])
    cy = float(cube[1])
    gx = float(ctx.get('grasp_offset_x', 0.03))
    hook_z = 0.030

    candidates = [
        (0.040, 0.055, 0.12),
        (0.040, 0.055, 0.10),
        (0.035, 0.055, 0.10),
        (0.030, 0.055, 0.10),
        (0.030, 0.0625, 0.09),
        (0.028, 0.0625, 0.08),
        (0.026, 0.070, 0.08),
        (0.026, 0.070, 0.075),
    ]

    for x_margin, y_offset, hover_z in candidates:
        tx = cx + x_margin - (0.15 - gx)
        ty = cy - y_offset
        if robot.move([tx, ty, hover_z], 0.0):
            if robot.move([tx, ty, hook_z], 0.0):
                ctx['hook_tcp'] = np.array([tx, ty, hook_z], dtype=float)
                ctx['hook_hover_z'] = hover_z
                return

    raise RuntimeError('Failed to position hook behind cube')


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    gx = float(ctx.get('grasp_offset_x', 0.03))

    for attempt in range(2):
        hook_tcp = np.asarray(ctx['hook_tcp'], dtype=float)
        tx0 = float(hook_tcp[0])
        ty0 = float(hook_tcp[1])
        hook_z = float(hook_tcp[2])
        cube_y_est = float(ctx['cube_xyz'][1])

        target_dist = 0.50
        dx_sq = target_dist * target_dist - cube_y_est * cube_y_est
        if dx_sq > 0.04:
            cube_x_goal = base_x + math.sqrt(dx_sq)
        else:
            cube_x_goal = base_x + 0.20

        tx_end = cube_x_goal + 0.02 - (0.15 - gx)
        tx_end = max(tx_end, base_x + 0.25)

        last_tx = tx0
        if tx_end < tx0:
            dist_x = tx0 - tx_end
            n_steps = max(1, int(math.ceil(dist_x / 0.04)))
            for i in range(1, n_steps + 1):
                frac = i / float(n_steps)
                tx = tx0 + frac * (tx_end - tx0)
                if robot.move([tx, ty0, hook_z], 0.0):
                    last_tx = tx

        lift_z = float(ctx.get('hook_hover_z', 0.12))
        robot.move([last_tx, ty0, lift_z], 0.0)

        if attempt == 0:
            cube_res = robot.find_color('blue')
            if cube_res is None:
                return
            new_cube = np.array(cube_res[0], dtype=float)
            dist = math.hypot(float(new_cube[0]) - base_x, float(new_cube[1]) - base_y)
            if dist < 0.57:
                return
            ctx['cube_xyz'] = new_cube
            hook(robot, ctx)